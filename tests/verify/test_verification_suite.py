"""Regression & soundness tests for RSInfer's 4-Tier Verification Engine and 100x optimizations."""

from __future__ import annotations

import time
from pathlib import Path

from core.change.blobs import BlobStore
from core.common.framework import FrameworkModules
from core.control.host import ingest, materialize
from core.manifest.checks import check_tree
from core.sourcetree import read_tree
from unit.runtime.imports import ImportGraph
from verify.collapsed import ENGINE_ROOT
from verify.mutants import run_mutant_benchmark
from verify.tier0_static import run_tier0
from verify.tier1_micro import run_tier1


def test_tier0_and_tier1_clean_baseline_pass() -> None:
    r0 = run_tier0(ENGINE_ROOT)
    assert r0.passed, r0.failures
    r1 = run_tier1()
    assert r1.passed, r1.failures


def test_hardlink_snapshots_and_cached_check_tree_are_fast(tmp_path: Path) -> None:
    repo = ENGINE_ROOT.parent
    bs = BlobStore(tmp_path / "blobs")
    files = ingest(bs, repo)
    snap1 = materialize(bs, files, tmp_path / "snaps")
    fw = FrameworkModules.default()
    # Warm cache
    check_tree(snap1, None, fw)
    ImportGraph(read_tree(snap1).modules)

    # Single-file mutation
    files2 = dict(files)
    fcfs = (ENGINE_ROOT / "policies/fcfs/unit.py").read_bytes()
    files2["engine/policies/fcfs/unit.py"] = bs.put(b"# cached bench\n" + fcfs)
    snap2 = materialize(bs, files2, tmp_path / "snaps")

    inodes1 = {p.stat().st_ino for p in snap1.rglob("*") if p.is_file()}
    inodes2 = {p.stat().st_ino for p in snap2.rglob("*") if p.is_file()}
    assert len(inodes2 - inodes1) == 1, "unchanged files must share hardlinked inodes"

    t0 = time.perf_counter()
    errs, _ = check_tree(snap2, None, fw)
    dt_ms = (time.perf_counter() - t0) * 1000
    assert not errs
    assert dt_ms < 200.0, f"expected cached check_tree < 200 ms, got {dt_ms:.1f} ms"


def test_cpu_mutant_benchmark_kills_100_percent() -> None:
    res = run_mutant_benchmark(include_gpu=False)
    assert res["clean_baseline_passed"] is True
    assert res["escaped_mutants"] == 0, [m for m in res["mutants"] if not m["killed"]]
    assert res["killed_mutants"] == 30
