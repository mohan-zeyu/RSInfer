"""Canonical error taxonomy (E1-E12), report schemas, and PromotionCertificate."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from types import MappingProxyType
from typing import Any, Literal

ErrorClass = Literal[
    "E1_NUMERICAL",
    "E2_BATCH_INVARIANCE",
    "E3_PREFIX_CACHE",
    "E4_SPECULATION",
    "E5_CUDA_GRAPH",
    "E6_HOT_COLD_PARITY",
    "E7_STATIC_BLAST_RADIUS",
    "E8_PROTOCOL_DISTRIBUTED",
    "E9_MEMORY_ALLOCATOR",
    "E10_LIVE_AVAILABILITY",
    "E11_ANTI_GAMING",
    "E12_SECURITY_CONCURRENCY",
]

ALL_ERROR_CLASSES: tuple[ErrorClass, ...] = (
    "E1_NUMERICAL",
    "E2_BATCH_INVARIANCE",
    "E3_PREFIX_CACHE",
    "E4_SPECULATION",
    "E5_CUDA_GRAPH",
    "E6_HOT_COLD_PARITY",
    "E7_STATIC_BLAST_RADIUS",
    "E8_PROTOCOL_DISTRIBUTED",
    "E9_MEMORY_ALLOCATOR",
    "E10_LIVE_AVAILABILITY",
    "E11_ANTI_GAMING",
    "E12_SECURITY_CONCURRENCY",
)

ERROR_DESCRIPTIONS = MappingProxyType({
    "E1_NUMERICAL": "Kernel/model numerical precision, full-logit KL parity, and NaN/Inf freedom",
    "E2_BATCH_INVARIANCE": "Batch=1 vs Batch=N equivalence, chunked prefill parity, and clean slot reuse",
    "E3_PREFIX_CACHE": "Radix/GDN/SWA/HiCache prefix reuse, eviction, and cross-tier consistency",
    "E4_SPECULATION": "Speculative decoding (MTP/EAGLE) draft-verify-accept-commit invariants",
    "E5_CUDA_GRAPH": "Real CUDA Graph replay rate, padding safety, stale-catalog guards, and buffer aliasing",
    "E6_HOT_COLD_PARITY": "Paired hot-reloaded vs fresh cold-started engine equivalence (no Heisenbugs)",
    "E7_STATIC_BLAST_RADIUS": "AST hygiene, dynamic-import/mutable-global bans, non-.py & framework change planning",
    "E8_PROTOCOL_DISTRIBUTED": "2PC atomicity, Bug #8 idle pause, parallel abort relaunch, and lease/in_doubt safety",
    "E9_MEMORY_ALLOCATOR": "Reload VRAM drift <= 2 MiB, free-memory budgeting, and rollback GC/cache reclamation",
    "E10_LIVE_AVAILABILITY": "HTTP Gate zero-503-on-refuse, /ready split-brain check, and abort cache preservation",
    "E11_ANTI_GAMING": "Protected paths, EOS enforcement, full-vocab integrity, and non-memorization probes",
    "E12_SECURITY_CONCURRENCY": "Multi-agent CAS (--base), IDOR cancellation prevention, and OpenAI contract checks",
})


@dataclass(frozen=True)
class CheckResult:
    name: str
    error_class: ErrorClass
    tier: int
    passed: bool
    duration_ms: float
    detail: str = ""
    metrics: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CostMetrics:
    wall_ms: float
    cpu_ms: float
    peak_rss_mb: float
    peak_vram_mb: float = 0.0


@dataclass(frozen=True)
class TierReport:
    tier: int
    name: str
    passed: bool
    checks: tuple[CheckResult, ...]
    cost: CostMetrics

    @property
    def failures(self) -> tuple[CheckResult, ...]:
        return tuple(c for c in self.checks if not c.passed)


@dataclass(frozen=True)
class PromotionCertificate:
    identity: str
    env_fingerprint: str
    hardware_tag: str
    tiers_passed: tuple[int, ...]
    error_classes_verified: tuple[ErrorClass, ...]
    total_wall_ms: float
    peak_rss_mb: float
    peak_vram_mb: float
    signature_sha256: str

    @classmethod
    def issue(
        cls,
        *,
        identity: str,
        env_fingerprint: str,
        hardware_tag: str,
        reports: tuple[TierReport, ...],
    ) -> PromotionCertificate:
        tiers = tuple(r.tier for r in reports if r.passed)
        classes = tuple(sorted({c.error_class for r in reports for c in r.checks if c.passed}))
        total_wall = round(sum(r.cost.wall_ms for r in reports), 2)
        peak_rss = round(max((r.cost.peak_rss_mb for r in reports), default=0.0), 2)
        peak_vram = round(max((r.cost.peak_vram_mb for r in reports), default=0.0), 2)
        payload = json.dumps(
            {
                "identity": identity,
                "env_fingerprint": env_fingerprint,
                "hardware_tag": hardware_tag,
                "tiers_passed": tiers,
                "error_classes_verified": classes,
                "checks": [(c.name, c.error_class, c.passed) for r in reports for c in r.checks],
            },
            sort_keys=True,
        ).encode()
        sig = hashlib.sha256(payload).hexdigest()
        return cls(
            identity=identity,
            env_fingerprint=env_fingerprint,
            hardware_tag=hardware_tag,
            tiers_passed=tiers,
            error_classes_verified=classes,  # type: ignore[arg-type]
            total_wall_ms=total_wall,
            peak_rss_mb=peak_rss,
            peak_vram_mb=peak_vram,
            signature_sha256=sig,
        )


@dataclass(frozen=True)
class VerificationReport:
    passed: bool
    tiers: tuple[TierReport, ...]
    certificate: PromotionCertificate | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
