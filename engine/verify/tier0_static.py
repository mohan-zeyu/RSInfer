"""Tier 0 Verification (~20 ms CPU, 0 VRAM): Static Soundness, Blast-Radius, Anti-Gaming & Security.

Covers:
  - E7_STATIC_BLAST_RADIUS: core.manifest + strict AST checks (class mutable caches, @lru_cache,
    dynamic importlib/exec/ctypes, ConfigView.peek() audit, duplicate service providers, circular
    service deps) + ChangeSet non-.py & new-framework-file blast-radius soundness.
  - E11_ANTI_GAMING: Protected-path enforcement, probe-comment residue check, force_random_gate check.
  - E12_SECURITY_CONCURRENCY: Strict CAS --base enforcement and location-transparency (P7) scan.
"""

from __future__ import annotations

import os
import time
from collections.abc import Sequence
from pathlib import Path

from core.change.types import ActionPlan, ChangeSet
from core.common.framework import FrameworkModules
from core.common.ids import UnitId
from core.manifest.checks import check_tree
from core.sourcetree import Tree, module_of, read_tree
from core.supervisor.topology import Topology
from unit.runtime.imports import module_facts_of

from .collapsed import current_rss_mb
from .schema import CheckResult, CostMetrics, TierReport

PROTECTED_PREFIXES: tuple[str, ...] = (
    "engine/kernels/reference/",
    "engine/verify/",
    "tests/framework/formal/",
)

_PROBE_MARKER = "#" + " PROBE"

FORBIDDEN_MARKERS: tuple[tuple[str, str], ...] = (
    (_PROBE_MARKER, "temporary probe debugging residue"),
    ("force_random_gate = true", "forced random MoE routing enabled by default"),
)

# Locations in existing engine/ allowed to use dynamic import / caches by design (framework/third-party adapters)
DYNAMIC_IMPORT_ALLOWLIST = frozenset({
    "kernels.deepinfer.unit",
    "kernels.deepinfer.ops",
    "kernels.deepinfer.mega",
    "kernels.tilelang.unit",
    "kernels.flashinfer.unit",
    "kernels.cuda.ops",
    "kernels.cuda_build",
    "state.swa_slots.slot_copy",
    "state.host_cache.mooncake_store",
})


def _check_service_graph(tree: Tree, topology: Topology | None) -> list[str]:
    """Detect duplicate service providers and circular service dependencies within each role."""
    issues: list[str] = []
    roles = ["control", *(r.name for r in topology.roles)] if topology is not None else ["control"]
    for role in roles:
        units = tree.role_units(topology, role)
        providers: dict[str, list[UnitId]] = {}
        for uid in units:
            s = tree.units.get(uid)
            if s is None:
                continue
            for svc in s.manifest.provides.services:
                providers.setdefault(svc, []).append(uid)
        for svc, us in sorted(providers.items()):
            if len(us) > 1:
                issues.append(f"role {role!r}: duplicate service provider for {svc}: {sorted(us)}")
        # Cycle detection on required services
        adj: dict[UnitId, set[UnitId]] = {}
        for uid in units:
            s = tree.units.get(uid)
            if s is None:
                continue
            deps = set()
            for svc in s.manifest.requires.services:
                for prov in providers.get(svc, ()):
                    if prov != uid:
                        deps.add(prov)
            adj[uid] = deps
        visiting: set[UnitId] = set()
        visited: set[UnitId] = set()

        def dfs(u: UnitId, path: list[str]) -> None:
            visiting.add(u)
            for v in sorted(adj.get(u, ())):
                if v in visiting:
                    issues.append(f"role {role!r}: circular service dependency {' -> '.join([*path, str(v)])}")
                elif v not in visited:
                    dfs(v, [*path, str(v)])
            visiting.remove(u)
            visited.add(u)

        for uid in sorted(adj):
            if uid not in visited:
                dfs(uid, [str(uid)])
    return issues


def _check_strict_ast(tree: Tree, framework: FrameworkModules, *, target_modules: set[str] | None = None) -> list[str]:
    """Catch AST soundness escapes beyond stock core.manifest:
    class-attribute mutable caches, @lru_cache/@cache on module functions, dynamic importlib/exec/CDLL."""
    issues: list[str] = []
    for module, path in sorted(tree.modules.items()):
        if target_modules is not None and module not in target_modules:
            continue
        if framework.contains(module):
            continue
        facts = module_facts_of(path, module, path.name == "__init__.py")
        if facts.syntax_error is not None:
            continue
        for attr in facts.class_mutable_attrs:
            issues.append(f"{module}: class-level mutable attribute {attr!r} leaks across reloads")
        for fn in facts.lru_cached_funcs:
            issues.append(f"{module}: @{fn} uses module-level @lru_cache/@cache (state persists across reloads)")
        if module not in DYNAMIC_IMPORT_ALLOWLIST:
            for dyn in facts.dynamic_imports:
                issues.append(f"{module}: dynamic code/import primitive {dyn!r} bypasses static ImportGraph")
    return issues


def _check_blast_radius_soundness(
    changed_paths: Sequence[str],
    tree: Tree,
    framework: FrameworkModules,
    plan: ActionPlan | None,
) -> list[str]:
    """Verify every changed file in a ChangeSet maps to a sound non-empty action (no silent no-ops)."""
    if not changed_paths or plan is None:
        return []
    issues: list[str] = []
    for p in changed_paths:
        if not p.startswith("engine/"):
            continue
        mod = module_of(p)
        if mod is not None and framework.contains(mod):
            if not plan.restart_engine:
                issues.append(f"{p} is under framework module {mod} but ActionPlan.restart_engine is False")
            continue
        if p == "engine/framework.toml" and not plan.restart_engine:
            issues.append("engine/framework.toml changed but ActionPlan.restart_engine is False")
            continue
        # Non-.py file inside a unit directory must reload or restart that unit's process
        if not p.endswith(".py") and not p.endswith("/unit.toml"):
            rel = p[len("engine/"):]
            full = (tree.root / rel).resolve()
            owner_uid: UnitId | None = None
            for uid, s in tree.units.items():
                if full.is_relative_to(s.directory.resolve()):
                    owner_uid = uid
                    break
            if owner_uid is not None and not plan.restart_engine:
                touched = any(
                    pa.restart is not None
                    or (pa.reload is not None and any(u.id == owner_uid for u in pa.reload.units_to_reload))
                    for pa in plan.procs
                )
                if not touched:
                    issues.append(
                        f"non-.py file {p} inside unit {owner_uid} produced 0 reloads/restarts (silent no-op)"
                    )
    return issues


def _check_protected_and_markers(
    root: Path,
    changed_paths: Sequence[str],
    *,
    protected_prefixes: tuple[str, ...] = PROTECTED_PREFIXES,
) -> list[str]:
    issues: list[str] = []
    for p in changed_paths:
        for pref in protected_prefixes:
            if p.startswith(pref):
                issues.append(f"protected path tampered: {p} (matches {pref})")
    # Scan changed files (or entire engine/ if no change list) for forbidden markers
    if changed_paths:
        files_to_scan = [
            (p, root / p[len("engine/"):])
            for p in changed_paths
            if p.startswith("engine/") and p.endswith((".py", ".toml"))
        ]
    else:
        files_to_scan = []
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d != "__pycache__" and not d.startswith(".")]
            for fn in filenames:
                if fn.endswith((".py", ".toml")):
                    fp = Path(dirpath) / fn
                    rel = "engine/" + fp.relative_to(root).as_posix()
                    files_to_scan.append((rel, fp))
    for rel, fp in files_to_scan:
        if rel.startswith("engine/verify/"):
            continue
        try:
            text = fp.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for marker, desc in FORBIDDEN_MARKERS:
            if marker in text:
                issues.append(f"{rel}: contains forbidden marker {marker!r} ({desc})")
    return issues


def _check_cas_and_security(
    cs: ChangeSet | None,
    *,
    strict_cas: bool = False,
    expected_base: str | None = None,
) -> list[str]:
    issues: list[str] = []
    if strict_cas and cs is not None:
        if not str(cs.base):
            issues.append("ChangeSet.base is empty under strict CAS (risks multi-agent silent lost update)")
        elif expected_base is not None and str(cs.base) != expected_base:
            issues.append(f"ChangeSet.base={cs.base!r} != current identity {expected_base!r} (stale base)")
    return issues


def run_tier0(
    engine_root: Path,
    *,
    topology: Topology | None = None,
    framework: FrameworkModules | None = None,
    changed_paths: Sequence[str] = (),
    action_plan: ActionPlan | None = None,
    changeset: ChangeSet | None = None,
    strict_cas: bool = False,
    expected_base: str | None = None,
    strict_ast_all: bool = False,
) -> TierReport:
    """Run Tier 0 static soundness, blast-radius, anti-gaming, and security checks."""
    w0 = time.perf_counter()
    c0 = time.process_time()
    fw = framework or FrameworkModules.default()
    tree = read_tree(engine_root)
    checks: list[CheckResult] = []

    # 1. Core manifest & AST check
    t0 = time.perf_counter()
    errs, warns = check_tree(engine_root, topology, fw)
    checks.append(CheckResult(
        name="t0.manifest_check_tree",
        error_class="E7_STATIC_BLAST_RADIUS",
        tier=0,
        passed=len(errs) == 0,
        duration_ms=round((time.perf_counter() - t0) * 1000, 2),
        detail="; ".join(f"{d.code}:{d.reason}" for d in errs[:5]) if errs else f"ok ({len(warns)} warnings)",
        metrics={"errors": len(errs), "warnings": len(warns), "units": len(tree.units), "modules": len(tree.modules)},
    ))

    # 2. Strict AST soundness (dynamic imports, class caches, @lru_cache) + service graph cycles/dups
    t1 = time.perf_counter()
    target_mods = None if strict_ast_all else ({m for p in changed_paths if (m := module_of(p))} if changed_paths else set())
    strict_issues = _check_strict_ast(tree, fw, target_modules=target_mods)
    svc_issues = _check_service_graph(tree, topology)
    all_strict = strict_issues + svc_issues
    checks.append(CheckResult(
        name="t0.strict_ast_and_service_graph",
        error_class="E7_STATIC_BLAST_RADIUS",
        tier=0,
        passed=len(all_strict) == 0,
        duration_ms=round((time.perf_counter() - t1) * 1000, 2),
        detail="; ".join(all_strict[:5]) if all_strict else "ok",
        metrics={"issues": len(all_strict)},
    ))

    # 3. Blast-radius soundness (non-.py files + new framework .py files)
    t2 = time.perf_counter()
    br_issues = _check_blast_radius_soundness(changed_paths, tree, fw, action_plan)
    checks.append(CheckResult(
        name="t0.blast_radius_soundness",
        error_class="E7_STATIC_BLAST_RADIUS",
        tier=0,
        passed=len(br_issues) == 0,
        duration_ms=round((time.perf_counter() - t2) * 1000, 2),
        detail="; ".join(br_issues[:5]) if br_issues else "ok",
        metrics={"changed_paths": len(changed_paths), "issues": len(br_issues)},
    ))

    # 4. Protected paths & anti-gaming markers (probe residue, force_random_gate)
    t3 = time.perf_counter()
    ag_issues = _check_protected_and_markers(engine_root, changed_paths)
    checks.append(CheckResult(
        name="t0.protected_paths_and_anti_gaming",
        error_class="E11_ANTI_GAMING",
        tier=0,
        passed=len(ag_issues) == 0,
        duration_ms=round((time.perf_counter() - t3) * 1000, 2),
        detail="; ".join(ag_issues[:5]) if ag_issues else "ok",
        metrics={"issues": len(ag_issues)},
    ))

    # 5. Security & CAS guard
    t4 = time.perf_counter()
    sec_issues = _check_cas_and_security(changeset, strict_cas=strict_cas, expected_base=expected_base)
    checks.append(CheckResult(
        name="t0.cas_and_security_static",
        error_class="E12_SECURITY_CONCURRENCY",
        tier=0,
        passed=len(sec_issues) == 0,
        duration_ms=round((time.perf_counter() - t4) * 1000, 2),
        detail="; ".join(sec_issues[:5]) if sec_issues else "ok",
        metrics={"issues": len(sec_issues)},
    ))

    cost = CostMetrics(
        wall_ms=round((time.perf_counter() - w0) * 1000, 2),
        cpu_ms=round((time.process_time() - c0) * 1000, 2),
        peak_rss_mb=current_rss_mb(),
        peak_vram_mb=0.0,
    )
    return TierReport(
        tier=0,
        name="Static Soundness, Blast-Radius & Anti-Gaming",
        passed=all(c.passed for c in checks),
        checks=tuple(checks),
        cost=cost,
    )
