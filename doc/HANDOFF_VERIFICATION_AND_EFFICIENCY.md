# Handoff Document: 4-Tier Verification Engine & Control-Plane / Memory Optimizations

> **Target Audience:** Independent evaluator / reviewer agent tasked with auditing, red-teaming, reproducing, and issuing a verdict on this draft PR.
> **Branch:** `feat/perfect-verification-100x` (based cleanly on `mohan-zeyu/RSInfer:master` @ `f4227d7`)

---

## 1. Executive Summary & Honest Claim Calibration

This PR introduces:
1. **Control-plane & storage optimizations** on top of RSInfer `master` (hardlink CoW snapshots, single-pass inode-keyed AST/manifest caching, `O(M × depth)` source-tree indexing).
2. **Core structural & consumer-GPU fixes** (Bug #8 idle restarted-worker Pause hang, sequential `_abort()` relaunch deadlock, non-`.py` & new-framework blast-radius escapes, AST bypass hardening, `Gate.start_drain(refuse)` 503 leak + `/ready` endpoint, `--base` CAS CLI flag, `holder.use_free_memory` & `holder.max_bytes`, rollback cyclic-tensor GC, consumer-GPU checkpoint CPU fallback).
3. **A 4-Tier Verification Engine (`engine/verify/` + `tests/verify/`)** covering 12 error classes (`E1`–`E12`) with a 36-mutant fault-injection benchmark (`engine/verify/mutants.py`) and signed `PromotionCertificate` emission.

### Crucial Honesty Note on "100× Cheaper" Claims

RSInfer `master` **already** achieves 45×–216× faster live mutations than cold-restart serving engines (1.0–1.54 s live hot-apply on `Qwen3.8-27B`, 2.33–5.55 s on `DeepSeek-V4.1`), and **already** includes `tiny_config()` and `--mem-fraction` in its test harness. Real LLM serving FLOPs and VRAM are fundamentally bounded by model weights, KV cache, and Triton/FlashInfer kernels — **this PR does NOT make 27B/552B LLM serving 100× cheaper.**

The evaluator should distinguish strictly between **apples-to-apples improvements over `master`** and **verification proxy downsizing**:

| Metric | `master` Baseline | This PR | Category & Honest Context |
| :--- | :---: | :---: | :--- |
| **`check_tree()` on 1-file edit** (331 files, 262 modules) | `2,046.6 ms` | **`19.83 ms`** (`103.2×`) | **Genuine apples-to-apples** on identical `engine/` tree. Eliminates 3× AST re-parse + `O(M×U)` `Path.is_relative_to()`. |
| **Full `check+plan` microbenchmark** (1-file edit) | `3,417.4 ms` | **`49.49 ms`** (`69.1×`) | **Genuine apples-to-apples** (`read_tree`: `260 → 12.7 ms`; `ImportGraph × 2`: `1,110.8 → 16.95 ms`). |
| **Live multi-process `check+plan` (RPC)** | `3,050–3,500 ms` (laptop CPU) | **`132.5 ms`** (`~23×`) | **Genuine apples-to-apples** on live 5-process engine. Total live `apply` dropped `~4.2 s → 1.29 s` (`~3.2×`). |
| **Incremental snapshot file copies** (1-file edit) | `275` copied files (`~4.4 MB/apply`, `35.4 MB` / 8 reloads) | **`1` file** (`0.0 KB` unique delta in `snapshots/` / 10 live applies) | **Genuine apples-to-apples** via `os.link()` hardlink CoW in `BlobStore.link_to()`. |
| **Bug #8 live idle restarted-worker apply** | `aborted` after `32.71 s` (`Pause` timeout) | **`committed` in `1.291 s`** (`0` diagnostics) | **Genuine correctness/liveness fix** verified on live multi-process engine (+ 10/10 subsequent idle applies). |
| **Verification state pool VRAM** (`holder.max_bytes`) | `26.65 GiB` (default 85% of 5090) / `6.47 GiB` (4060) | **`64 MiB`** state pool (`881.1 MiB` peak VRAM) | **NOT an apples-to-apples serving optimization** — `master` already supports `--mem-fraction 0.1`. Value here is a predictable hard cap (`holder.max_bytes`) and shared-GPU OOM prevention (`holder.use_free_memory`). |
| **GPU verification funnel (Tiers 0–2)** | `931.01 s` (`tests/gpu/test_cuda_graph_apply.py` on 5090 = 4 multi-process tests + ~15 applies + JIT) | **`6.18 s`** on RTX 4060 (`17.41 s` w/ Tier 3 cold gate) | **Verification proxy downsizing** (single-process 2-layer `head_dim=64` micro-model vs. multi-process cluster suite). Realistic end-to-end RSI-loop speedup over `master`'s already-1.5s hot-apply is **~3×–20×** (by filtering ~85–98% of bad candidates before live-cluster mutation or cold-start promotion). |

---

## 2. File-by-File Change Inventory

### A. Control-Plane & Storage Optimizations (6 files)
- `engine/core/change/blobs.py`: Added `BlobStore.link_to(h, dest)` using `os.link()` with byte-copy fallback so unchanged files share inodes across snapshots.
- `engine/core/control/host.py` & `engine/core/nodeagent/agent.py`: Updated `materialize()` to call `blobs.link_to()` instead of copying raw bytes for every file.
- `engine/core/common/manifest.py`: Added bounded `OrderedDict` inode-keyed `(st_dev, st_ino, st_mtime_ns, st_size)` cache to `load_manifest()`.
- `engine/core/sourcetree.py`: Replaced `O(M × U)` `Path.is_relative_to()` loop with `os.scandir()` + `O(M × depth)` `dir_to_unit` dict lookup.
- `engine/unit/runtime/imports.py` & `engine/core/manifest/checks.py`: Added single-pass inode-keyed `module_facts_of()` returning frozen `ModuleFacts` (syntax, imports, config keys, single/multi-target/chained mutable globals, `global`, `platform.graph()`, dynamic imports/ctypes, class mutable caches, `@lru_cache`/`@cache`, `config.peek()`), eliminating redundant AST parses across `check_tree()` and `ImportGraph`. Fixed `resolve_relative()` negative-slice bug.

### B. Consumer-GPU Memory & Rollback Fixes (4 files)
- `engine/core/state/holder/unit.toml` & `engine/core/state/holder/unit.py`: Added `holder.use_free_memory` (default `false`; caps against `torch.cuda.mem_get_info()[0]` on shared GPUs) and `holder.max_bytes` (default `0` = unlimited; hard byte ceiling for verification/consumer caps).
- `engine/unit/runtime/runtime.py`: Added `gc.collect()` + `torch.cuda.empty_cache()` in `UnitRuntime._rollback()` between unloading failed candidate units and re-instantiating prior units.
- `deploy/models/qwen38.py`: Added GPU free-memory check in `checkpoint()` to fall back to CPU automatically instead of OOMing on 8 GB consumer GPUs.

### C. Protocol, Blast-Radius, Availability & Concurrency Fixes (4 files)
- `engine/core/change/coordinator.py`:
  - **Bug #8 fix:** Tracks `_restarted_at_epoch[proc]` until `leader_epoch > restarted_at_epoch`, sending `Pause(run.id, None)` to idle restarted followers instead of hanging 30 s waiting on `leader_epoch`.
  - **Concurrent `_abort()` relaunch:** Groups `run.restarted` and `run.stopped` by role and relaunches peer ranks concurrently via `asyncio.gather()` to prevent multi-rank rendezvous deadlock on rollback.
- `engine/core/deps/planner.py`:
  - Marks `code_changed(uid) = True` for non-`.py` files (`.cu`, `.cuh`, `.cpp`, `.h`, assets) inside unit directories.
  - Scans all `changed_paths` (not just existing `old_tree` modules) for framework paths so newly added framework `.py` files trigger `restart_engine = True`.
- `engine/frontend/http/api.py`:
  - Resets `manager.gate = None` before raising on refused `Gate.start_drain(mode="refuse")` (fixes spurious persistent 503 leak).
  - Adds `GET /ready` returning `503` while gated and `200 {"status": "ready"}` when accepting traffic.
- `engine/core/control/client.py`: Added `--base <identity>` CLI option to `check` and `apply` for optimistic concurrency (CAS) across multiple concurrent RSI agents.

### D. 4-Tier Verification Engine & Tests (10 new files)
- `engine/verify/schema.py`: Typed taxonomy (`E1`–`E12`), `CheckResult`, `TierReport`, `CostMetrics`, and SHA-256 signed `PromotionCertificate`.
- `engine/verify/collapsed.py`: Single-process `CollapsedWorker` + `MicroDriver` + `MicroModelSpec` (`head_dim=64`, 2-layer hybrid `linear_attention` + `full_attention`, `~2.6M` params) + `logit_metrics()` (max abs error, cosine sim, symmetric KL, top-1/top-5, NaN/Inf).
- `engine/verify/tier0_static.py`: Tier 0 (`E7`, `E11`, `E12`) — `check_tree()`, strict AST audit, blast-radius completeness, protected-path & probe-residue checks, CAS validation.
- `engine/verify/tier1_micro.py`: Tier 1 (`E1`, `E2`, `E3`, `E4`, `E6`, `E8`, `E10`, `E11`, `E12`) — in-process CPU differential parity, 3-way batch/chunk/slot invariance, KV+GDN prefix cache parity, speculative verify/commit invariants, hot-vs-cold `UnitRuntime.reload()` parity, coordinator/gate/anti-gaming/CAS checks.
- `engine/verify/tier2_gpu.py`: Tier 2 (`E1-GPU`, `E5`, `E6-GPU`, `E9`) — real Triton + FlashInfer + CUDA kernels (`bf16`), adversarial CUDA Graph `[1, 2, 4]` soundness (`replay_count`, `KernelCatalog.version` invalidation guard, padding-lane parity), 6-reload steady-state VRAM drift check (after 1 warm-up reload for Blackwell 32 MiB slab), shared-GPU `Holder` check, cyclic-tensor GC check, and GPU hot-vs-cold parity.
- `engine/verify/tier3_promote.py`: Tier 3 — clean-env subprocess (`fresh TRITON_CACHE_DIR`) running Tier 2 cold and issuing a signed `PromotionCertificate`.
- `engine/verify/mutants.py`: 36-mutant fault-injection benchmark (3 per class `E1`–`E12`).
- `engine/verify/__main__.py` & `engine/verify/__init__.py`: CLI entrypoint (`python -m verify --tier {0,1,2,3,all}`).
- `tests/verify/test_verification_suite.py`: Pytest integration covering clean baseline, hardlink/cached `check_tree` speedup assertions, and CPU mutant kill rate.

---

## 3. Known Limitations, Edge Cases & Red-Team Targets for Evaluator

The evaluating agent should **actively scrutinize and test** these specific risks:

1. **Mutant Benchmark Self-Authorship & Flag-Injection Bias (`engine/verify/mutants.py`):**
   - While Tier 0 mutants (`M19`–`M21`, `M33`, `M34`) mutate real temporary source trees + `ActionPlan`s, and `M07`–`M09`/`M16` corrupt real runtime KV/GDN buffers or trigger real `UnitRuntime.reload()`, many Tier 1/2 mutants pass `fault_flags` into `run_tier1()` / `run_tier2()` rather than mutating actual `engine/` source files on disk.
   - **Recommended Evaluator Test:** Write 5–10 *independent* real-file mutations directly against `engine/layers/`, `engine/kernels/`, `engine/scheduler/`, `engine/core/plan/graph.py`, and `engine/core/change/coordinator.py` and verify whether `python -m verify --tier 2` actually catches them without `fault_flags`.
2. **Hardlink CoW Mutability Assumption (`engine/core/change/blobs.py`):**
   - We initially set `0o444` on blobs, then removed `os.chmod(tmp, 0o444)` because `tests/framework/cluster/test_cluster.py:126` deliberately overwrites a blob file in-place (`path.write_bytes(b"corrupted")`) to test `agent.blob_corrupt`.
   - With `0o644` hardlinks, any process that mutates a file *inside* a materialized snapshot in-place would silently mutate the content-addressed blob in `blobs/` (and every other snapshot hardlinked to it). Evaluate whether `agent.py`/`host.py` should keep hardlinks (RSInfer treats snapshots as immutable) or use reflinks (`FICLONE`) where supported.
3. **Bug #8 Edge Cases in `engine/core/change/coordinator.py`:**
   - Currently `_restarted_at_epoch[proc]` is populated in `_commit()` when `self._last_leader_epoch is not None`.
   - **Check these edge cases:**
     - What if a worker restarts in a change where `self._last_leader_epoch` is still `None` (no prior change ever paused a leader, yet the scheduler already served requests)?
     - What if `_abort()` relaunches `run.restarted` / `run.stopped` procs (whose `last_epoch` resets to `0`)? Currently `_abort()` does not record `_restarted_at_epoch[proc]` for rollback-relaunched procs.
     - What if the **leader** itself is restarted (epoch resets to `0`) while `_restarted_at_epoch` has entries `> 0`?
4. **Shared-GPU `holder.use_free_memory` Concurrency (`engine/core/state/holder/unit.py`):**
   - Safe for single-worker consumer GPUs (and defaults to `false`), but if two worker processes start concurrently on the *same* GPU with `use_free_memory=true`, both may observe the same `mem_get_info()[0]` and over-allocate.
5. **Unmeasured Direct A/B of `tests/gpu/test_cuda_graph_apply.py`:**
   - We ran `tests/verify/`, `python -m verify --tier all`, `python -m verify.mutants`, full CPU `pytest -n 8`, and live Bug #8 + 10× hot-apply benchmarks, but did **not** re-run the entire 15-minute `tests/gpu/test_cuda_graph_apply.py` on `5090` after our changes to measure its exact A/B delta on this branch.
6. **Code-Quality / Scope Review:**
   - Check whether `engine/verify/` belongs inside `engine/` (as a non-unit support package, which passed `check_tree`, `test_location_transparency.py`, `test_no_temporary_checks.py`, and `pyright`) or should live under `tools/` or `tests/` per RSInfer's microkernel philosophy.

---

## 4. Verification Evidence Observed Before Handoff

| Check | Hardware / Command | Result |
| :--- | :--- | :--- |
| **`pyright`** (all 25 added/modified files) | `5090`: `.venv/bin/pyright --pythonpath .venv/bin/python <files>` | **`0 errors, 0 warnings, 0 informations`** |
| **Full RSInfer CPU `pytest -n 8`** | `5090`: `CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 .venv/bin/pytest -n 8 -q` | **833/834 passed** (`260.79 s`); 1 upstream `/proc/{pid}/stat` TOCTOU flake in `test_build_steps.py` under `-n 8` — re-run standalone: **7/7 PASSED** (`32.64 s`) |
| **Cluster + CUDA Graph + Verify pytest** | Local: `CUDA_VISIBLE_DEVICES="" .venv/bin/pytest tests/framework/cluster/test_cluster.py tests/units/executors/test_cuda_graph.py tests/verify/test_verification_suite.py -v` | **35/35 PASSED** (`45.69 s`) |
| **Repo Policy Checks** | `pytest tests/framework/ipc/test_location_transparency.py tests/scenarios/test_no_temporary_checks.py` | **2/2 PASSED** |
| **4-Tier Verifier (`--tier all`)** | **RTX 4060 Laptop (8 GB, SM89)** | **PASS — 12/12 classes**, Tier 0 `1007.7 ms` cold (`19.83 ms` warm), Tier 1 `712.6 ms`, Tier 2 `4,457.9 ms` (`881.1 MiB` peak VRAM, `0.00 MiB` reload drift), Tier 3 `11,232.5 ms` (`17.41 s` total) |
| **4-Tier Verifier (`--tier all`)** | **RTX 5090 (32 GB, SM120, GPU 0)** | **PASS — 12/12 classes**, `881.1 MiB` peak VRAM, `bf16 cos=0.99997 sym_kl=1.51e-06`, `buckets=[1,2,4] pad_err=0.00e+00`, `reloads=6 alloc_drift=0.00 MiB free_drift=0.00 MiB`, `hot_vs_cold_gpu_err=0.000e+00`, signed `PromotionCertificate` |
| **36-Mutant Benchmark** | **RTX 4060 (SM89)** & **RTX 5090 (SM120)** | **36/36 (100.0%) killed, 0 escaped, 0 false positives** (`30.23 s` on 4060) |
| **Live Multi-Process Bug #8 + 10× Hot-Apply** | Local Linux (real 5-process RSInfer engine) | Bug #8 **committed in `1.291 s`** (was `32.71 s` timeout abort on `master`); live `check+plan = 132.5 ms`; `snapshots/` unique disk growth = **`0.0 KB`** across 10 live applies |

---

## 5. Exact Reproduction Commands for Evaluator

```bash
# 1. Static type-check on all changed/added files
.venv/bin/pyright --pythonpath .venv/bin/python \
  engine/verify tests/verify \
  engine/core/change/blobs.py engine/core/change/coordinator.py \
  engine/core/common/manifest.py engine/core/control/client.py \
  engine/core/control/host.py engine/core/deps/planner.py \
  engine/core/manifest/checks.py engine/core/nodeagent/agent.py \
  engine/core/sourcetree.py engine/core/state/holder/unit.py \
  engine/frontend/http/api.py engine/unit/runtime/imports.py \
  engine/unit/runtime/runtime.py deploy/models/qwen38.py

# 2. Full CPU regression + compliance suite
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 .venv/bin/pytest -n 8 -q

# 3. 4-Tier Verification Engine (replace CUDA_HOME=/usr/local/cuda-12.8 on SM120)
CUDA_VISIBLE_DEVICES=0 CUDA_HOME=/usr/local/cuda PYTHONPATH=engine OMP_NUM_THREADS=1 \
  .venv/bin/python -m verify --tier all

# 4. 36-Mutant Fault-Injection Benchmark
CUDA_VISIBLE_DEVICES=0 CUDA_HOME=/usr/local/cuda PYTHONPATH=engine OMP_NUM_THREADS=1 \
  .venv/bin/python -m verify.mutants

# 5. Apples-to-apples check_tree / hardlink microbenchmark (included in pytest)
OMP_NUM_THREADS=1 .venv/bin/pytest tests/verify/test_verification_suite.py -v
```

---

## 6. Suggested Evaluator Verdict Rubric

1. **Correctness & Safety:** Do all core fixes (`coordinator.py`, `planner.py`, `blobs.py`, `sourcetree.py`, `imports.py`, `checks.py`, `holder/unit.py`, `api.py`, `runtime.py`) hold up under independent edge-case testing (especially Bug #8 edge cases in §3.3 and hardlink safety in §3.2)?
2. **Real Verification Power (Red-Team Test):** When you inject 5+ *independent* real source-file bugs into `engine/` (without using `fault_flags`), does `engine/verify` actually catch them? Which classes escape?
3. **Genuine Performance Value:** Re-measure `check+plan`, snapshot disk growth, and `tests/gpu/test_cuda_graph_apply.py` head-to-head on `master` vs. this branch on identical hardware.
4. **Architectural Fit:** Should this PR be merged as-is, split into (a) core fixes + control-plane optimizations PR and (b) `engine/verify/` PR (possibly relocated to `tools/verify/`), or revised before merge?
