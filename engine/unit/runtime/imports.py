"""Static import graph of engine modules, read from source with ``ast``.

Python has no equivalent of Node's ``ModuleJob.linked`` that Cordis HMR walks,
so the graph comes from the source files themselves. Imports anywhere in a file
count (including inside functions), and a module depends on its parent
packages, whose ``__init__`` runs first: both err on the side of reloading more.
"""

from __future__ import annotations

import ast
from collections import OrderedDict, deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
import os
from pathlib import Path

MUTABLE_CALLS = frozenset({"list", "dict", "set", "bytearray", "defaultdict", "deque", "OrderedDict", "Counter"})
READ_METHODS = frozenset({"get", "peek"})


@dataclass(frozen=True)
class ModuleFacts:
    """Single-pass AST summary cached by immutable inode ``(dev, ino, mtime_ns, size, module, is_package)``."""

    syntax_error: tuple[int | None, str] | None
    imports: frozenset[str]
    config_keys: frozenset[str]
    mutable_globals: tuple[str, ...]
    global_stmts: tuple[tuple[str, ...], ...]
    calls_graph: bool
    dynamic_imports: tuple[str, ...]
    class_mutable_attrs: tuple[str, ...]
    lru_cached_funcs: tuple[str, ...]
    config_peek_keys: frozenset[str]


def resolve_relative(module: str, is_package: bool, level: int, target: str | None) -> str:
    package = module if is_package else module.rpartition(".")[0]
    parts = package.split(".") if package else []
    if level > 1:
        drop = level - 1
        parts = parts[:-drop] if drop < len(parts) else []
    base = ".".join(parts)
    if target:
        base = f"{base}.{target}" if base else target
    return base


def _is_config_expr(node: ast.expr) -> bool:
    return (isinstance(node, ast.Name) and node.id == "config") or \
        (isinstance(node, ast.Attribute) and node.attr == "config")


def _is_mutable_expr(value: ast.expr) -> bool:
    if isinstance(value, ast.List | ast.Dict | ast.Set | ast.ListComp | ast.DictComp | ast.SetComp):
        return True
    if isinstance(value, ast.Call):
        func = value.func
        name = func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else ""
        return name in MUTABLE_CALLS
    return False


def _extract_mutable_targets(node: ast.stmt) -> list[str]:
    found: list[str] = []
    if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
        if node.value is not None and not node.target.id.startswith("__") and _is_mutable_expr(node.value):
            found.append(node.target.id)
    elif isinstance(node, ast.Assign):
        if isinstance(node.value, ast.Tuple | ast.List) and len(node.targets) == 1 \
                and isinstance(node.targets[0], ast.Tuple | ast.List):
            for t, v in zip(node.targets[0].elts, node.value.elts, strict=False):
                if isinstance(t, ast.Name) and not t.id.startswith("__") and _is_mutable_expr(v):
                    found.append(t.id)
        elif _is_mutable_expr(node.value):
            for target in node.targets:
                if isinstance(target, ast.Name) and not target.id.startswith("__"):
                    found.append(target.id)
    return found


def _scan_source(data: bytes, filename: str, module: str, is_package: bool) -> ModuleFacts:
    try:
        tree = ast.parse(data, filename=filename)
    except (SyntaxError, ValueError) as e:
        lineno = e.lineno if isinstance(e, SyntaxError) else None
        reason = e.msg if isinstance(e, SyntaxError) else str(e)
        return ModuleFacts((lineno, reason), frozenset(), frozenset(), (), (), False, (), (), (), frozenset())

    imports: set[str] = set()
    config_keys: set[str] = set()
    config_peek_keys: set[str] = set()
    mutable_globals: list[str] = []
    global_stmts: list[tuple[str, ...]] = []
    calls_graph = False
    dynamic_imports: list[str] = []
    class_mutable_attrs: list[str] = []
    lru_cached_funcs: list[str] = []

    for top in tree.body:
        mutable_globals.extend(_extract_mutable_targets(top))
        if isinstance(top, ast.ClassDef):
            for stmt in top.body:
                for attr_name in _extract_mutable_targets(stmt):
                    class_mutable_attrs.append(f"{top.name}.{attr_name}")
        elif isinstance(top, ast.FunctionDef | ast.AsyncFunctionDef):
            for dec in top.decorator_list:
                fn = dec.func if isinstance(dec, ast.Call) else dec
                dname = fn.id if isinstance(fn, ast.Name) else fn.attr if isinstance(fn, ast.Attribute) else ""
                if dname in ("lru_cache", "cache"):
                    lru_cached_funcs.append(top.name)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = resolve_relative(module, is_package, node.level, node.module)
            else:
                base = node.module or ""
            if base:
                imports.add(base)
            for alias in node.names:
                if alias.name != "*":
                    imports.add(f"{base}.{alias.name}" if base else alias.name)
        elif isinstance(node, ast.Global):
            global_stmts.append(tuple(node.names))
        elif isinstance(node, ast.Subscript) and _is_config_expr(node.value) \
                and isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str):
            config_keys.add(node.slice.value)
        elif isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Attribute):
                if func.attr in READ_METHODS and _is_config_expr(func.value) and node.args \
                        and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                    config_keys.add(node.args[0].value)
                    if func.attr == "peek":
                        config_peek_keys.add(node.args[0].value)
                elif func.attr == "graph":
                    owner = func.value
                    if (isinstance(owner, ast.Attribute) and owner.attr == "platform") or \
                            (isinstance(owner, ast.Name) and owner.id == "platform"):
                        calls_graph = True
                elif func.attr in ("import_module", "load_library", "CDLL"):
                    dynamic_imports.append(func.attr)
            elif isinstance(func, ast.Name) and func.id in ("__import__", "exec", "eval"):
                dynamic_imports.append(func.id)

    return ModuleFacts(
        syntax_error=None,
        imports=frozenset(imports),
        config_keys=frozenset(config_keys),
        mutable_globals=tuple(mutable_globals),
        global_stmts=tuple(global_stmts),
        calls_graph=calls_graph,
        dynamic_imports=tuple(dynamic_imports),
        class_mutable_attrs=tuple(class_mutable_attrs),
        lru_cached_funcs=tuple(lru_cached_funcs),
        config_peek_keys=frozenset(config_peek_keys),
    )


_FACTS_CACHE: OrderedDict[tuple[int, int, int, int, str, bool], ModuleFacts] = OrderedDict()
_FACTS_CACHE_MAX = 8192


def module_facts_of(path: Path, module: str, is_package: bool) -> ModuleFacts:
    """Single-pass AST scan cached by immutable inode ``(dev, ino, mtime_ns, size)`` so hardlinked
    snapshots across directories share 100% cache hits."""
    st = path.stat()
    key = (st.st_dev, st.st_ino, st.st_mtime_ns, st.st_size, module, is_package)
    cached = _FACTS_CACHE.get(key)
    if cached is not None:
        _FACTS_CACHE.move_to_end(key)
        return cached
    facts = _scan_source(path.read_bytes(), str(path), module, is_package)
    _FACTS_CACHE[key] = facts
    if len(_FACTS_CACHE) > _FACTS_CACHE_MAX:
        _FACTS_CACHE.popitem(last=False)
    return facts


def imports_of(path: Path, module: str, is_package: bool) -> frozenset[str]:
    """Every module name ``path`` may import (some may be attributes, not modules). Raises
    ``SyntaxError`` if the file does not parse: callers reading candidate code check syntax
    first (``core.manifest`` reports it as ``manifest.syntax_error``)."""
    facts = module_facts_of(path, module, is_package)
    if facts.syntax_error is not None:
        lineno, reason = facts.syntax_error
        err = SyntaxError(reason)
        err.lineno = lineno
        raise err
    return facts.imports


def parents(module: str) -> list[str]:
    parts = module.split(".")
    return [".".join(parts[:i]) for i in range(1, len(parts))]


def scan_root(root: Path) -> dict[str, Path]:
    """All importable ``.py`` modules under ``root`` (packages need ``__init__.py``)."""
    out: dict[str, Path] = {}

    def walk(directory: str, prefix: str) -> None:
        try:
            entries = sorted(os.scandir(directory), key=lambda e: e.name)
        except OSError:
            return
        for entry in entries:
            name = entry.name
            if name.startswith(".") or name == "__pycache__":
                continue
            if entry.is_dir(follow_symlinks=False):
                if name.isidentifier():
                    init_path = os.path.join(entry.path, "__init__.py")
                    if os.path.isfile(init_path):
                        mod = f"{prefix}{name}"
                        out[mod] = Path(init_path)
                        walk(entry.path, f"{mod}.")
            elif name.endswith(".py") and name != "__init__.py":
                stem = name[:-3]
                if stem.isidentifier():
                    out[f"{prefix}{stem}"] = Path(entry.path)

    walk(os.fspath(root), "")
    return out


class ImportGraph:
    """Edges from a module to the modules (within the given set) it imports."""

    def __init__(self, modules: Mapping[str, Path]) -> None:
        self.modules = dict(modules)
        self.edges: dict[str, set[str]] = {}
        for name, path in self.modules.items():
            is_package = path.name == "__init__.py"
            targets = set(imports_of(path, name, is_package)) | set(parents(name))
            self.edges[name] = {t for t in targets if t in self.modules and t != name}

    def importers_closure(self, changed: Iterable[str]) -> set[str]:
        """``changed`` plus every module that imports one of them, transitively."""
        reverse: dict[str, set[str]] = {}
        for src, targets in self.edges.items():
            for t in targets:
                reverse.setdefault(t, set()).add(src)
        seen = {c for c in changed}
        queue = deque(seen)
        while queue:
            for importer in reverse.get(queue.popleft(), ()):
                if importer not in seen:
                    seen.add(importer)
                    queue.append(importer)
        return seen

    def imports_closure(self, start: Iterable[str]) -> set[str]:
        """``start`` plus everything it imports, transitively."""
        seen = {s for s in start if s in self.modules}
        queue = deque(seen)
        while queue:
            for target in self.edges.get(queue.popleft(), ()):
                if target not in seen:
                    seen.add(target)
                    queue.append(target)
        return seen
