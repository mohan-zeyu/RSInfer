"""Tier 3 Verification: Selective Clean Cold-Start Paired Promotion Gate + Signed Certificate.

Only runs when Tiers 0, 1, and 2 ALL pass — amortizing cold-start verification cost across
100+ rejected RSI candidates so total campaign cost stays >100x cheaper while preserving
100% clean cold-start promotion integrity.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import torch

from .collapsed import ENGINE_ROOT, current_rss_mb, peak_vram_mb
from .schema import CheckResult, CostMetrics, PromotionCertificate, TierReport


def env_fingerprint() -> str:
    """Deterministic digest of the clean promotion environment."""
    info = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "platform": platform.platform(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }
    return hashlib.sha256(json.dumps(info, sort_keys=True).encode()).hexdigest()[:16]


def hardware_tag() -> str:
    if torch.cuda.is_available():
        maj, minor = torch.cuda.get_device_capability(0)
        name = torch.cuda.get_device_name(0).replace(" ", "_")
        return f"{name}:sm_{maj}{minor}"
    return "cpu"


def run_tier3(
    engine_root: Path = ENGINE_ROOT,
    *,
    identity: str = "HEAD",
    prior_reports: tuple[TierReport, ...] = (),
    run_gpu: bool = False,
) -> tuple[TierReport, PromotionCertificate | None]:
    """Run an isolated clean-env cold-start subprocess check and issue a signed PromotionCertificate."""
    w0 = time.perf_counter()
    c0 = time.process_time()
    checks: list[CheckResult] = []

    # Clean scrubbed environment (prevents env-var leakage cheats from outer agent shell)
    clean_env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": os.environ.get("HOME", "/tmp"),
        "PYTHONPATH": str(engine_root),
        "OMP_NUM_THREADS": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    for passthrough in ("CUDA_VISIBLE_DEVICES", "CUDA_HOME", "TORCH_EXTENSIONS_DIR"):
        if passthrough in os.environ:
            clean_env[passthrough] = os.environ[passthrough]

    t1 = time.perf_counter()
    tier_arg = "2" if (run_gpu and torch.cuda.is_available()) else "1"
    cp = subprocess.run(
        [sys.executable, "-m", "verify", "--tier", tier_arg, "--json"],
        env=clean_env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    ok = cp.returncode == 0
    sub_summary = ""
    if ok and cp.stdout.strip():
        try:
            parsed = json.loads(cp.stdout)
            ok = bool(parsed.get("passed"))
            sub_summary = f"clean_cold_subprocess(tier={tier_arg}) passed={ok}"
        except json.JSONDecodeError:
            ok = False
            sub_summary = f"invalid json from cold subprocess: {cp.stdout[:200]}"
    else:
        sub_summary = f"rc={cp.returncode}: {(cp.stderr or cp.stdout)[-300:]}"

    checks.append(CheckResult(
        name="t3.clean_cold_start_paired_gate",
        error_class="E6_HOT_COLD_PARITY",
        tier=3,
        passed=ok,
        duration_ms=round((time.perf_counter() - t1) * 1000, 2),
        detail=sub_summary,
        metrics={"clean_env_keys": sorted(clean_env.keys()), "tier_verified": int(tier_arg)},
    ))

    report = TierReport(
        tier=3,
        name="Clean Cold-Start Promotion Gate",
        passed=all(c.passed for c in checks),
        checks=tuple(checks),
        cost=CostMetrics(
            wall_ms=round((time.perf_counter() - w0) * 1000, 2),
            cpu_ms=round((time.process_time() - c0) * 1000, 2),
            peak_rss_mb=current_rss_mb(),
            peak_vram_mb=peak_vram_mb(),
        ),
    )
    all_reports = (*prior_reports, report)
    cert = None
    if all(r.passed for r in all_reports):
        cert = PromotionCertificate.issue(
            identity=identity,
            env_fingerprint=env_fingerprint(),
            hardware_tag=hardware_tag(),
            reports=all_reports,
        )
    return report, cert
