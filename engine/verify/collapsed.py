"""Collapsed single-process isomorphic micro-model harness (100x cheaper compute & VRAM).

Preserves 100% of RSInfer's real unit contracts, UnitRuntime, state stores, kernels, CUDA Graphs,
and scheduler/ledger logic inside a single process at ~300x-1000x lower weight/FLOP cost.
"""

from __future__ import annotations

import os
import resource
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file
from transformers.cache_utils import DynamicCache
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

from core.common.ids import HostId, Identity, ProcId, UnitId
from core.common.result import Failed
from core.context.config import config_entries
from core.contracts.columns import Column, ragged
from core.contracts.records import AddedRow, BatchPlan, RowDelta, StateAssign, StateCopy, StateOps, StateTrack
from core.contracts.sampling import SamplingParams
from core.sourcetree import read_tree
from platforms.torch_eager import TorchEagerPlatform
from unit.runtime import ProcessPlan, UnitRuntime, UnitSpec

ENGINE_ROOT = Path(__file__).resolve().parents[1]

QWEN_MICRO_UNITS: tuple[str, ...] = (
    "core.kernels",
    "kernels.reference",
    "kernels.torch_graph",
    "kernels.triton",
    "kernels.flashinfer",
    "kernels.cuda",
    "core.state.weights",
    "core.state.holder",
    "state.kv_paged",
    "state.gdn_slots",
    "state.host_cache",
    "worker.batch",
    "layers.linear",
    "layers.embedding",
    "layers.norm",
    "layers.rope",
    "layers.activation",
    "layers.sampler",
    "layers.attn",
    "layers.gdn",
    "models.qwen38",
    "core.plan",
    "executors.pytorch",
)

CPU_MICRO_UNITS: tuple[str, ...] = tuple(
    u for u in QWEN_MICRO_UNITS if u not in ("kernels.triton", "kernels.flashinfer", "kernels.cuda")
)


def current_rss_mb() -> float:
    """Current process resident memory (MiB) from Linux /proc/self/statm or getrusage."""
    try:
        pages = int(Path("/proc/self/statm").read_text().split()[1])
        return round(pages * os.sysconf("SC_PAGE_SIZE") / (1024 * 1024), 2)
    except OSError:
        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def peak_vram_mb() -> float:
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        return round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
    return 0.0


@dataclass(frozen=True)
class MicroModelSpec:
    """Scale-invariant isomorphic Qwen3.8 hybrid (GDN + Full GQA) micro-model."""

    vocab_size: int = 256
    hidden_size: int = 64
    intermediate_size: int = 128
    num_hidden_layers: int = 2
    num_attention_heads: int = 4
    num_key_value_heads: int = 2
    head_dim: int = 16
    linear_num_key_heads: int = 2
    linear_num_value_heads: int = 4
    linear_key_head_dim: int = 16
    linear_value_head_dim: int = 16
    linear_conv_kernel_dim: int = 4
    layer_types: tuple[str, ...] = ("linear_attention", "full_attention")

    @classmethod
    def gpu_flashinfer(cls) -> MicroModelSpec:
        """FlashInfer-valid head_dim=64 isomorphic hybrid model (~2 MiB weights vs 55.6 GiB)."""
        return cls(
            vocab_size=256,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=64,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            linear_key_head_dim=64,
            linear_value_head_dim=64,
            linear_conv_kernel_dim=4,
            layer_types=("linear_attention", "full_attention"),
        )

    def to_hf_config(self) -> Qwen3_5TextConfig:
        cfg_kwargs: dict[str, Any] = dict(
            vocab_size=self.vocab_size,
            hidden_size=self.hidden_size,
            intermediate_size=self.intermediate_size,
            num_hidden_layers=self.num_hidden_layers,
            num_attention_heads=self.num_attention_heads,
            num_key_value_heads=self.num_key_value_heads,
            head_dim=self.head_dim,
            linear_num_key_heads=self.linear_num_key_heads,
            linear_num_value_heads=self.linear_num_value_heads,
            linear_key_head_dim=self.linear_key_head_dim,
            linear_value_head_dim=self.linear_value_head_dim,
            linear_conv_kernel_dim=self.linear_conv_kernel_dim,
            full_attention_interval=len(self.layer_types),
            layer_types=list(self.layer_types),
            tie_word_embeddings=False,
        )
        return Qwen3_5TextConfig(**cfg_kwargs)


def build_micro_checkpoint(
    spec: MicroModelSpec,
    out_dir: Path,
    *,
    dtype: str = "f32",
    seed: int = 17,
    include_mtp: bool = False,
) -> tuple[Qwen3_5ForCausalLM, Path]:
    """Build deterministic CPU micro-checkpoint + frozen HF reference model in <100 ms & 0 VRAM."""
    torch_dtype = {"f32": torch.float32, "bf16": torch.bfloat16, "f16": torch.float16}[dtype]
    torch.manual_seed(seed)
    hf_cfg = spec.to_hf_config()
    hf_cls: Any = Qwen3_5ForCausalLM
    hf: Any = hf_cls(hf_cfg).to(dtype=torch_dtype).eval()
    with torch.no_grad():
        for p in hf.parameters():
            if p.dim() == 1:
                p.add_(0.1 * torch.randn_like(p))
    out_dir.mkdir(parents=True, exist_ok=True)
    tensors = {k: v.detach().cpu().contiguous() for k, v in hf.state_dict().items()}
    if include_mtp:
        gen = torch.Generator().manual_seed(seed + 99)
        h, inter = spec.hidden_size, spec.intermediate_size
        heads, kv, hd = spec.num_attention_heads, spec.num_key_value_heads, spec.head_dim

        def _w(*shape: int) -> torch.Tensor:
            return (0.05 * torch.randn(*shape, generator=gen)).to(dtype=torch_dtype)

        p = "mtp.layers.0."
        mtp = {
            "mtp.pre_fc_norm_embedding.weight": _w(h),
            "mtp.pre_fc_norm_hidden.weight": _w(h),
            "mtp.fc.weight": _w(h, 2 * h),
            p + "self_attn.q_proj.weight": _w(2 * heads * hd, h),
            p + "self_attn.k_proj.weight": _w(kv * hd, h),
            p + "self_attn.v_proj.weight": _w(kv * hd, h),
            p + "self_attn.o_proj.weight": _w(h, heads * hd),
            p + "self_attn.q_norm.weight": _w(hd),
            p + "self_attn.k_norm.weight": _w(hd),
            p + "mlp.gate_proj.weight": _w(inter, h),
            p + "mlp.up_proj.weight": _w(inter, h),
            p + "mlp.down_proj.weight": _w(h, inter),
            p + "input_layernorm.weight": _w(h),
            p + "post_attention_layernorm.weight": _w(h),
            "mtp.norm.weight": _w(h),
        }
        save_file({k: v.contiguous() for k, v in mtp.items()}, str(out_dir / "mtp.safetensors"))
    save_file(tensors, str(out_dir / "model.safetensors"), metadata={"format": "pt"})
    return hf, out_dir


def hf_greedy(model: Qwen3_5ForCausalLM, prompt: list[int], steps: int) -> tuple[list[int], list[torch.Tensor]]:
    """HF reference generation with DynamicCache."""
    cache = DynamicCache(config=model.config)
    tokens: list[int] = []
    logits: list[torch.Tensor] = []
    with torch.no_grad():
        device = next(model.parameters()).device
        ids = torch.tensor([prompt], device=device)
        for _ in range(steps):
            out = model(ids, past_key_values=cache, use_cache=True)
            step = out.logits[0, -1].detach().cpu()
            logits.append(step)
            tokens.append(int(step.argmax()))
            ids = torch.tensor([[tokens[-1]]], device=device)
    return tokens, logits


def logit_metrics(actual: torch.Tensor, expected: torch.Tensor) -> dict[str, float]:
    """Full-distribution differential metrics (catches subtle tail & KL shifts hidden by top-1)."""
    a = actual.detach().float().cpu().reshape(-1, actual.shape[-1])
    b = expected.detach().float().cpu().reshape(-1, expected.shape[-1])
    if a.shape != b.shape:
        return {
            "shape_mismatch": 1.0,
            "has_nonfinite": 1.0,
            "max_abs_err": float("inf"),
            "mean_abs_err": float("inf"),
            "cosine_sim": 0.0,
            "sym_kl": float("inf"),
            "top1_match": 0.0,
            "top5_overlap": 0.0,
        }
    has_nonfinite = bool(not torch.isfinite(a).all() or not torch.isfinite(b).all())
    if has_nonfinite:
        return {
            "shape_mismatch": 0.0,
            "has_nonfinite": 1.0,
            "max_abs_err": float("inf"),
            "mean_abs_err": float("inf"),
            "cosine_sim": 0.0,
            "sym_kl": float("inf"),
            "top1_match": 0.0,
            "top5_overlap": 0.0,
        }
    diff = (a - b).abs()
    cos = torch.nn.functional.cosine_similarity(a, b, dim=-1).mean().item()
    p = torch.softmax(a, dim=-1).clamp_min(1e-9)
    q = torch.softmax(b, dim=-1).clamp_min(1e-9)
    kl_pq = (p * (p.log() - q.log())).sum(dim=-1).mean().item()
    kl_qp = (q * (q.log() - p.log())).sum(dim=-1).mean().item()
    top1 = (a.argmax(dim=-1) == b.argmax(dim=-1)).float().mean().item()
    k = min(5, a.shape[-1])
    top_a = a.topk(k, dim=-1).indices
    top_b = b.topk(k, dim=-1).indices
    overlaps = [len(set(top_a[i].tolist()) & set(top_b[i].tolist())) / k for i in range(a.shape[0])]
    return {
        "shape_mismatch": 0.0,
        "has_nonfinite": 0.0,
        "max_abs_err": float(diff.max().item()),
        "mean_abs_err": float(diff.mean().item()),
        "cosine_sim": float(cos),
        "sym_kl": float(0.5 * (kl_pq + kl_qp)),
        "top1_match": float(top1),
        "top5_overlap": float(sum(overlaps) / max(1, len(overlaps))),
    }


class CollapsedWorker:
    """Single-process real RSInfer worker stack (zero subprocess spawn, capped VRAM)."""

    def __init__(
        self,
        hf_config: dict[str, Any],
        *,
        platform: Any = None,
        units: Sequence[str] | None = None,
        code_root: Path = ENGINE_ROOT,
        page_size: int = 4,
        config: Mapping[str, Any] | None = None,
        **extra: Any,
    ) -> None:
        self.code_root = code_root
        tree = read_tree(code_root)
        unit_ids = tuple(units) if units is not None else CPU_MICRO_UNITS
        self.specs = [UnitSpec(tree.units[UnitId(u)].manifest) for u in unit_ids]
        all_manifests = [s.manifest for s in tree.units.values()]
        defaults: dict[str, Any] = {
            "model.hf_config": hf_config,
            "model.dtype": "f32",
            "state.gdn.conv_dtype": "f32",
            "state.kv.page_size": page_size,
            "state.kv.pages": 32,
            "state.gdn.slots": 8,
            "batch.max_rows": 8,
            "batch.max_context_len": 64,
            "holder.cpu_bytes": 16 * 1024 * 1024,
        }
        overrides = {**defaults, **(dict(config) if config else {}), **extra}
        entries = config_entries([s.manifest for s in self.specs], all_manifests, overrides)
        proc = ProcId(HostId("verify"), "worker", 0)
        self.runtime = UnitRuntime(proc, platform=platform or TorchEagerPlatform())
        loaded = self.runtime.load_process_plan(
            ProcessPlan(proc, Identity("verify-base"), self.specs, config=entries, code_root=str(code_root))
        )
        if isinstance(loaded, Failed):
            self.runtime.unload_all().unwrap()
        loaded.unwrap()

    def service(self, name: str) -> Any:
        found = self.runtime.lookup(name)
        assert found is not None, f"missing service {name}: {self.runtime.snapshot()}"
        return found

    def unit(self, uid: str) -> Any:
        return self.runtime.instance(UnitId(uid))

    def close(self) -> None:
        self.runtime.unload_all().unwrap()


@dataclass
class _MicroReq:
    row: int
    request: int
    known: list[int]
    sampling: SamplingParams
    prompt_len: int = 0
    computed: int = 0
    pages: list[int] = field(default_factory=list[int])
    slot: int = 0
    in_batch: bool = False
    previous: bool = False

    @property
    def outputs(self) -> list[int]:
        return self.known[self.prompt_len:]


@dataclass
class MicroDriver:
    """Minimal in-process step driver matching RSInfer's real scheduler record protocol."""

    worker: CollapsedWorker
    page_size: int = 4
    slot_kind: str = "gdn.slots"
    requests: dict[int, _MicroReq] = field(default_factory=dict[int, _MicroReq])
    next_page: int = 0
    next_slot: int = 0
    epoch: int = 0
    full: bool = True
    removed: list[int] = field(default_factory=list[int])

    def add(self, row: int, prompt: list[int], *, seed: int = 0, temperature: float = 0.0) -> _MicroReq:
        r = _MicroReq(row, 100 + row, list(prompt), SamplingParams(temperature=temperature, seed=seed), len(prompt))
        r.slot, self.next_slot = self.next_slot, self.next_slot + 1
        self.requests[row] = r
        return r

    def remove(self, row: int) -> None:
        del self.requests[row]
        self.removed.append(row)

    def step(
        self,
        chunks: dict[int, int],
        *,
        copies: list[StateCopy] | None = None,
        fresh_slots: bool = True,
        track: list[StateTrack] | None = None,
    ) -> Any:
        executor = self.worker.service("executor@1")
        reqs = self.requests
        rows = list(chunks)
        added = [AddedRow(r.row, r.request, r.sampling) for r in reqs.values() if self.full or not r.in_batch]
        assign: dict[str, dict[int, list[int]]] = {"kv.paged": {}, self.slot_kind: {}}
        for r in reqs.values():
            if self.full or not r.in_batch:
                if r.pages:
                    assign["kv.paged"][r.row] = list(r.pages)
                if fresh_slots or self.full:
                    assign[self.slot_kind][r.row] = [r.slot]
        tokens: list[int] = []
        prev: list[int] = []
        for row in rows:
            r, n = reqs[row], chunks[row]
            need = -(-(r.computed + n) // self.page_size) - len(r.pages)
            new = list(range(self.next_page, self.next_page + max(need, 0)))
            self.next_page += len(new)
            r.pages += new
            if new:
                assign["kv.paged"].setdefault(row, []).extend(new)
            use_prev = r.previous and n == 1 and r.computed == len(r.known) - 1
            prev.append(int(use_prev))
            if not use_prev:
                tokens += r.known[r.computed:r.computed + n]
        delta = RowDelta(added, Column.of("i32", [] if self.full else self.removed), self.full)
        state = StateOps(
            [StateAssign(kind, Column.of("i32", list(m)), *ragged("i32", m.values())) for kind, m in assign.items() if m],
            copies or [],
            track or [],
        )
        decoding = all(chunks[row] == 1 and reqs[row].computed >= len(reqs[row].known) - 1 for row in rows)
        prefilling = all(reqs[row].computed + chunks[row] <= len(reqs[row].known) for row in rows)
        plan = BatchPlan(
            Column.of("i32", rows),
            Column.of("i32", list(chunks.values())),
            Column.of("i32", [reqs[row].computed for row in rows]),
            Column.of("i64", tokens),
            Column.of("u8", prev),
            "decode" if decoding else "prefill" if prefilling else "mixed",
            0,
            prompt_lengths=Column.of("i32", [reqs[row].prompt_len for row in rows]),
        )
        self.epoch += 1
        result = executor.submit(self.epoch, delta, plan, state)
        if not hasattr(result, "finish"):
            return result
        self.full, self.removed = False, []
        sampled = result.finish()
        for r in self.requests.values():
            r.in_batch = True
        for row, token in zip(sampled.rows.values(), sampled.tokens.values(), strict=True):
            r = self.requests[int(row)]
            r.computed += chunks[int(row)]
            ends = r.computed >= len(r.known)
            if ends:
                r.known.append(int(token))
            r.previous = ends
        return result

    def generate(self, rows: list[int], steps: int, *, chunk: int | None = None) -> dict[int, list[torch.Tensor]]:
        out: dict[int, list[torch.Tensor]] = {row: [] for row in rows}
        while any(len(self.requests[row].outputs) < steps for row in rows):
            chunks: dict[int, int] = {}
            for row in rows:
                r = self.requests[row]
                if len(r.outputs) < steps:
                    left = len(r.known) - r.computed
                    chunks[row] = min(left, chunk) if chunk else left
            result = self.step(chunks)
            for i, row in enumerate(chunks):
                if self.requests[row].previous:
                    out[row].append(result.logits[i].detach().cpu().clone())
        return out
