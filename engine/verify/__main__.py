"""CLI entry point for the RSInfer 4-Tier Verification Engine.

Usage:
  PYTHONPATH=engine python -m verify --tier all|0|1|2|3 [--json] [--reloads N]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

from .collapsed import ENGINE_ROOT
from .schema import PromotionCertificate, TierReport, VerificationReport
from .tier0_static import run_tier0
from .tier1_micro import run_tier1
from .tier2_gpu import run_tier2
from .tier3_promote import run_tier3


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="verify", description="RSInfer 4-Tier Verification Suite (E1-E12)")
    ap.add_argument("--tier", choices=["0", "1", "2", "3", "all", "cpu"], default="all")
    ap.add_argument("--engine-root", type=Path, default=ENGINE_ROOT)
    ap.add_argument("--reloads", type=int, default=6)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    reports: list[TierReport] = []
    cert: PromotionCertificate | None = None

    if args.tier in ("0", "all", "cpu"):
        r0 = run_tier0(args.engine_root)
        reports.append(r0)
        if not r0.passed and args.tier in ("all", "cpu"):
            return _emit(reports, None, as_json=args.json)

    if args.tier in ("1", "all", "cpu"):
        r1 = run_tier1()
        reports.append(r1)
        if not r1.passed and args.tier in ("all", "cpu"):
            return _emit(reports, None, as_json=args.json)

    if args.tier in ("2", "all"):
        if torch.cuda.is_available() or args.tier == "2":
            r2 = run_tier2(reloads=args.reloads)
            reports.append(r2)
            if not r2.passed and args.tier == "all":
                return _emit(reports, None, as_json=args.json)

    if args.tier in ("3", "all", "cpu"):
        r3, cert = run_tier3(args.engine_root, prior_reports=tuple(reports), run_gpu=(args.tier == "all"))
        reports.append(r3)

    return _emit(reports, cert, as_json=args.json)


def _emit(reports: list[TierReport], cert: PromotionCertificate | None, *, as_json: bool) -> int:
    passed = all(r.passed for r in reports)
    vr = VerificationReport(passed=passed, tiers=tuple(reports), certificate=cert)
    if as_json:
        print(json.dumps(vr.to_dict(), indent=2, default=str))
    else:
        for r in reports:
            status = "PASS" if r.passed else "FAIL"
            print(
                f"[Tier {r.tier}: {r.name}] {status} | wall={r.cost.wall_ms:.1f}ms "
                f"rss={r.cost.peak_rss_mb:.1f}MiB vram={r.cost.peak_vram_mb:.1f}MiB"
            )
            for c in r.checks:
                mark = "OK" if c.passed else "FAIL"
                print(f"  [{mark}] {c.error_class:24s} {c.name:42s} ({c.duration_ms:6.1f}ms) {c.detail}")
        if cert is not None:
            print(
                f"\nPromotionCertificate: sig={cert.signature_sha256[:16]}... "
                f"tiers={cert.tiers_passed} classes={len(cert.error_classes_verified)}/12 "
                f"wall={cert.total_wall_ms:.1f}ms peak_vram={cert.peak_vram_mb:.1f}MiB"
            )
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
