"""Static checks of an engine source tree (doc/specs/control-plane.md §3).

Everything here reads files; nothing imports or runs unit code. The rules are
the ones that make "unload, then load again" reliable (modules.html ③ §6), plus
the cross-checks between what a unit declares and what its code does.
"""

from __future__ import annotations

from collections.abc import Mapping
import os
from pathlib import Path
from types import MappingProxyType

from core.common.framework import FrameworkModules
from core.common.ids import UnitId
from core.common.result import Diagnostic, diag
from core.sourcetree import Tree, read_tree
from core.supervisor.topology import Topology
from unit.runtime.imports import ModuleFacts, module_facts_of

COMPONENT = "core.manifest"

CONTROL_ROLE = "control"
HOST_SERVICES: Mapping[str, frozenset[str]] = MappingProxyType({
    CONTROL_ROLE: frozenset({"ctrl.change@1", "ctrl.supervisor@1", "ctrl.blobs@1", "ctrl.events@1", "ctrl.self@1"}),
})
"""Services the control host provides; every other process host provides ``proc.control@1`` and
``proc.streams@1``."""
PROCESS_HOST_SERVICES = frozenset({"proc.control@1", "proc.streams@1"})

NATIVE_SUFFIXES = (".so", ".pyd")


def check_tree(root: Path, topology: Topology | None, framework: FrameworkModules
               ) -> tuple[list[Diagnostic], list[Diagnostic]]:
    """Errors (nothing may run) and warnings."""
    tree = read_tree(root)
    errors = list(tree.errors)
    warnings: list[Diagnostic] = []
    scanned = _scan_all(tree, errors)
    _entries(tree, errors)
    _config(tree, scanned, errors, warnings)
    _roles(tree, topology, errors)
    _imports(tree, scanned, framework, errors)
    _modules(tree, scanned, framework, errors)
    _natives(tree, errors, warnings)
    return errors, warnings


def _scan_all(tree: Tree, errors: list[Diagnostic]) -> dict[str, ModuleFacts]:
    """Single-pass inode-cached AST facts for every module (avoids double-parsing across
    ``check_tree`` and ``ImportGraph``, and reuses cached facts across hardlinked snapshots)."""
    out: dict[str, ModuleFacts] = {}
    for module, path in sorted(tree.modules.items()):
        facts = module_facts_of(path, module, path.name == "__init__.py")
        if facts.syntax_error is not None:
            lineno, reason = facts.syntax_error
            where = f"{path.relative_to(tree.root).as_posix()}"
            if lineno is not None:
                where += f", line {lineno}"
            errors.append(diag(COMPONENT, "syntax", f"{module} does not parse ({where}): {reason}",
                               subject=tree.owner.get(module) or module, code="manifest.syntax_error"))
            continue
        out[module] = facts
    return out


def _entries(tree: Tree, errors: list[Diagnostic]) -> None:
    for uid, s in tree.units.items():
        unit = s.manifest.unit
        if unit.entry_module not in tree.modules:
            errors.append(diag(COMPONENT, "manifest", f"entry module {unit.entry_module} does not exist",
                               subject=uid, code="manifest.missing_entry"))
        if not unit.build:
            continue
        if unit.build_module not in tree.modules:
            errors.append(diag(COMPONENT, "manifest", f"build module {unit.build_module} does not exist",
                               subject=uid, code="manifest.missing_entry"))
        elif (other := tree.owner.get(unit.build_module)) is not None and other != uid:
            errors.append(diag(COMPONENT, "imports", f"build step {unit.build} is code of {other}", subject=uid,
                               code="manifest.cross_unit_import", hint="a unit builds with its own code"))


def _config(tree: Tree, scanned: Mapping[str, ModuleFacts], errors: list[Diagnostic],
            warnings: list[Diagnostic]) -> None:
    owners: dict[str, list[UnitId]] = {}
    for uid, s in tree.units.items():
        for key in s.manifest.config:
            owners.setdefault(key, []).append(uid)
    for key, us in sorted(owners.items()):
        if len(us) > 1:
            errors.append(diag(COMPONENT, "config", f"key {key!r} is declared by {sorted(us)}", subject=key,
                               code="manifest.config_owner", hint="one unit owns a key; the others list it in [reads]"))
    for uid, s in sorted(tree.units.items()):
        for key in s.manifest.reads.config:
            if key not in owners:
                errors.append(diag(COMPONENT, "config", f"reads {key!r}, which no unit declares", subject=uid,
                                   code="manifest.undeclared_read"))
        readable = s.manifest.readable_keys()
        used: set[str] = set()
        for module in s.modules:
            if module in scanned:
                used |= scanned[module].config_keys
        for key in sorted(used - readable):
            errors.append(diag(COMPONENT, "config", f"code reads {key!r}, which its manifest does not declare",
                               subject=uid, code="manifest.read_not_declared",
                               hint="add it to [config] (if this unit owns it) or [reads]"))
        if any(module not in scanned for module in s.modules):
            continue  # its unread keys may be read by the code that does not parse
        for key in sorted(set(s.manifest.reads.config) - used):
            warnings.append(diag(COMPONENT, "config", f"declares it reads {key!r}, but its code never does",
                                 subject=uid, code="manifest.unused_read", severity="warning"))


def _roles(tree: Tree, topology: Topology | None, errors: list[Diagnostic]) -> None:
    roles = [CONTROL_ROLE, *(r.name for r in topology.roles)] if topology is not None else [CONTROL_ROLE]
    for role in roles:
        units = tree.role_units(topology, role)
        provided = set(HOST_SERVICES.get(role, PROCESS_HOST_SERVICES))
        for uid in units:
            s = tree.units.get(uid)
            if s is None:
                errors.append(diag(COMPONENT, "topology", f"role {role!r} lists {uid}, which does not exist",
                                   subject=uid, code="manifest.unknown_unit"))
                continue
            if role not in s.manifest.unit.process:
                errors.append(diag(COMPONENT, "topology", f"is placed in role {role!r} but its process list is "
                                   f"{s.manifest.unit.process}", subject=uid, code="manifest.wrong_role"))
            provided |= set(s.manifest.provides.services)
        for uid in units:
            s = tree.units.get(uid)
            if s is None:
                continue
            for name in s.manifest.requires.services:
                if name not in provided:
                    errors.append(diag(COMPONENT, "services", f"requires {name}, which nothing in role {role!r} "
                                       "provides", subject=uid, code="manifest.unprovided_service",
                                       hint="it would wait in PENDING forever"))


def _imports(tree: Tree, scanned: Mapping[str, ModuleFacts], framework: FrameworkModules,
             errors: list[Diagnostic]) -> None:
    for module, uid in sorted(tree.owner.items()):
        facts = scanned.get(module)
        if facts is None:
            continue
        for name in sorted(facts.imports):
            target = _resolve(name, tree.modules)
            if target is None or framework.contains(target):
                continue
            other = tree.owner.get(target)
            if other is not None and other != uid:
                errors.append(diag(COMPONENT, "imports", f"{module} imports {target}, code of {other}", subject=uid,
                                   code="manifest.cross_unit_import",
                                   hint="reach other units through their services (ctx.use), never their objects"))


def _resolve(name: str, modules: dict[str, Path]) -> str | None:
    """The module an imported name refers to (``a.b.c`` may be attribute ``c`` of module ``a.b``)."""
    parts = name.split(".")
    while parts:
        candidate = ".".join(parts)
        if candidate in modules:
            return candidate
        parts.pop()
    return None


def _modules(tree: Tree, scanned: Mapping[str, ModuleFacts], framework: FrameworkModules,
             errors: list[Diagnostic]) -> None:
    for module, facts in sorted(scanned.items()):
        if framework.contains(module):
            continue
        uid = tree.owner.get(module)
        subject = uid or module
        for target in facts.mutable_globals:
            errors.append(diag(COMPONENT, "rules", f"{module}: module-level {target!r} is mutable", subject=subject,
                               code="manifest.mutable_global",
                               hint="keep it on the instance, or in a state unit if it must survive a reload; "
                                    "constants can be tuples, frozensets or MappingProxyType"))
        for names in facts.global_stmts:
            errors.append(diag(COMPONENT, "rules", f"{module}: 'global {', '.join(names)}'",
                               subject=subject, code="manifest.mutable_global"))
        captures = uid is not None and tree.units[uid].manifest.capabilities.captures_graph
        if uid is not None and not captures and facts.calls_graph:
            errors.append(diag(COMPONENT, "rules", f"{module} calls platform.graph() but {uid} is not a plan unit",
                               subject=uid, code="manifest.graph_outside_plan",
                               hint="only units with capabilities.captures_graph record graphs"))


def _natives(tree: Tree, errors: list[Diagnostic], warnings: list[Diagnostic]) -> None:
    root_str = os.fspath(tree.root)
    prefix_len = len(root_str) + 1
    for uid, s in sorted(tree.units.items()):
        declared = set(s.manifest.capabilities.native_extensions)
        present: set[str] = set()
        stack = [os.fspath(s.directory)]
        while stack:
            cur = stack.pop()
            try:
                with os.scandir(cur) as it:
                    for entry in it:
                        name = entry.name
                        if name == "__pycache__":
                            continue
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(entry.path)
                        elif name.endswith(NATIVE_SUFFIXES) and entry.is_file(follow_symlinks=False):
                            present.add(entry.path[prefix_len:].replace(os.sep, "/"))
            except OSError:
                pass
        for path in sorted(present - declared):
            errors.append(diag(COMPONENT, "native", f"{path} is not in capabilities.native_extensions", subject=uid,
                               code="manifest.undeclared_native",
                               hint="a native module cannot be unloaded; declared ones restart the process"))
        for path in sorted(declared - present):
            warnings.append(diag(COMPONENT, "native", f"declares {path}, which is not in the tree", subject=uid,
                                 code="manifest.missing_native", severity="warning"))

