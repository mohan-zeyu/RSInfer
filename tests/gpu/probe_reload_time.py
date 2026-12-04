"""Where the time of a hot reload goes: trace the calls of the thread that executes a change and say
which of them the seconds went to (doc/evaluations/kernel-reload-breakdown-plan.md).

A change's result already has the time of each phase (``timings_s``: check+plan, prepare, pause,
execute, commit) and ``core.plan`` logs the seconds of each graph bucket. Neither says what a long
``execute`` did besides recording. This fills that in without touching the repository's units, the
way the skill has checks made (「在引擎里做检查」): in a copy of the workspace, marked ``# PROBE``.

    python tests/gpu/probe_reload_time.py --run <run directory> [--source <workspace>]
        [--inject engine/kernels/reference/unit.py] [--touch engine/kernels/reference/ops.py]
        [--repeat 2] [--threshold 0.05] [--py-spy]

What it does to the engine of ``--run``, which has to be empty (no requests):

1. ``install``: applies a copy of ``--source`` whose ``--inject`` module sets, when it is imported, a
   ``sys.setprofile`` hook on the importing thread, the one that reloads. The hook times every Python
   and C call of that thread and writes those of ``--threshold`` seconds or more to
   ``reload_probe.trace`` in the process's directory, with the call's depth and where it was made.
2. ``reload-N`` (``--repeat`` times): appends a comment to ``--touch`` in the copy and applies it.
   These are the measured reloads: the hook is on before the old units close, and stays on.
3. ``uninstall``: applies the copy with the hook taken off again.
4. ``restore``: applies ``--source``, so the engine serves the repository's code as before. Nothing
   traces this one: its time is the reload's without the hook's overhead (about 0.3 µs a call).

Then it reads each measured reload's calls and prints, per process, the seconds by call (a call's
own time: what its traced callees did not take) and the tree of the long calls. ``--py-spy`` also
records each traced process with ``py-spy --native`` during the measured reloads, for the frames
below Python (needs py-spy and the right to ptrace).

Should the tool die between the steps, the hook takes itself off ``--window`` seconds after the last
apply that imported it; ``apply --source <workspace>`` brings the repository's code back."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
TRACE = "reload_probe.trace"

TRACER = '''

# PROBE (tests/gpu/probe_reload_time.py): the calls of the reloading thread that take @THRESHOLD@ s or more.
def _probe_reload_tracer(on: bool = @ON@, threshold: float = @THRESHOLD@, window: float = @WINDOW@) -> None:
    import os
    import sys
    import threading
    import time
    from typing import Any

    state: Any = sys.__dict__.get("_rsinfer_reload_probe")
    if not on:
        if state is not None:
            sys.setprofile(None)
            del sys.__dict__["_rsinfer_reload_probe"]
            os.write(state["fd"], f"PROBE OFF t={time.time():.3f}\\n".encode())
            os.close(state["fd"])
        return
    if state is not None:  # tracing since an earlier apply: the same hook goes on, through this reload
        state["until"] = time.time() + window
        os.write(state["fd"], f"PROBE IMPORT t={time.time():.3f}\\n".encode())
        return
    fd = os.open("@TRACE@", os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    state = {"fd": fd, "until": time.time() + window}
    sys.__dict__["_rsinfer_reload_probe"] = state
    clock, write = time.perf_counter, os.write
    epoch = time.time() - clock()
    started: list[float] = []

    def hook(frame: Any, event: str, arg: Any) -> None:
        if event == "call" or event == "c_call":
            started.append(clock())
        elif started:
            at = started.pop()
            took = clock() - at
            if took >= threshold:
                try:
                    code = frame.f_code
                    if event == "return":
                        name = f"{code.co_filename}:{code.co_firstlineno} {code.co_qualname}"
                    else:
                        name = (f"{code.co_filename}:{frame.f_lineno} C:{getattr(arg, '__module__', None) or ''}."
                                f"{getattr(arg, '__qualname__', type(arg).__name__)}")
                    write(fd, f"PROBE CALL depth={len(started)} start={epoch + at:.6f} took={took:.6f} "
                              f"{name}\\n".encode())
                except Exception:  # noqa: BLE001 - a probe must not fail the reload it watches
                    pass

    def expire() -> None:
        if sys.__dict__.get("_rsinfer_reload_probe") is not state:
            return  # taken off since
        left = state["until"] - time.time()
        if left > 0:  # imported again since: wait for that apply's window
            later = threading.Timer(left + 1.0, expire)
            later.daemon = True
            later.start()
            return
        threading.setprofile_all_threads(None)
        del sys.__dict__["_rsinfer_reload_probe"]
        write(fd, b"PROBE EXPIRED\\n")

    timer = threading.Timer(window + 1.0, expire)
    timer.daemon = True
    timer.start()
    write(fd, f"PROBE ARM pid={os.getpid()} t={time.time():.3f} threshold={threshold}\\n".encode())
    sys.setprofile(hook)


_probe_reload_tracer()
'''

CALL = re.compile(r"PROBE CALL depth=(?P<depth>\d+) start=(?P<start>[0-9.]+) took=(?P<took>[0-9.]+) (?P<name>.+)$")
MARK = re.compile(r"PROBE MARK (?P<label>\S+) (?P<edge>begin|end) t=(?P<t>[0-9.]+)")
ARM = re.compile(r"PROBE ARM pid=(?P<pid>\d+) ")


@dataclass
class Call:
    name: str
    depth: int
    start: float
    took: float
    calls: list[Call] = field(default_factory=list["Call"])

    @property
    def own(self) -> float:
        """What its traced callees did not take: its own code, and its calls under the threshold."""
        return max(0.0, self.took - sum(c.took for c in self.calls))


@dataclass
class Applied:
    label: str
    seconds: float
    code: int
    summary: dict[str, Any]


def short(name: str) -> str:
    """A call's name with its file as ``engine/...`` (a snapshot's or a workspace's), or by its last parts."""
    path, _, rest = name.partition(" ")
    file, _, line = path.rpartition(":")
    at = file.rfind("/engine/")
    file = file[at + 1:] if at >= 0 else "/".join(file.split("/")[-3:])
    return f"{file}:{line} {rest}"


def build_workspace(source: Path, workspace: Path, inject: str, *, on: bool, threshold: float, window: float) -> None:
    """A copy of the workspace's ``engine/`` with the tracer at the end of the ``inject`` module."""
    shutil.rmtree(workspace / "engine", ignore_errors=True)
    shutil.copytree(source / "engine", workspace / "engine", ignore=shutil.ignore_patterns("__pycache__"))
    module = workspace / inject
    if not module.is_file():
        raise SystemExit(f"--inject {inject}: no such module in {source}")
    tracer = (TRACER.replace("@ON@", repr(on)).replace("@THRESHOLD@", repr(threshold))
              .replace("@WINDOW@", repr(window)).replace("@TRACE@", TRACE))
    module.write_text(module.read_text(encoding="utf-8").rstrip("\n") + "\n" + tracer, encoding="utf-8")


def control_address(run: Path) -> str:
    path = run / "control" / "control.json"
    if not path.is_file():
        raise SystemExit(f"{run}: no engine has come up here (no control/control.json)")
    return str(json.loads(path.read_text())["control"])


def apply(control: str, source: Path, label: str, timeout: float) -> Applied:
    """One ``apply --source``: its wall-clock time as the caller sees it, and the change's summary."""
    env = {**os.environ, "PYTHONPATH": str(REPO / "engine")}
    started = time.time()
    p = subprocess.run([sys.executable, "-m", "core.control.client", "--control", control, "apply", "--source",
                        str(source), "--intent", f"reload probe: {label}"],
                       env=env, capture_output=True, text=True, timeout=timeout)
    seconds = time.time() - started
    try:
        summary: dict[str, Any] = json.loads(p.stdout)
    except json.JSONDecodeError:
        summary = {"status": "no reply", "stdout": p.stdout[-2000:], "stderr": p.stderr[-2000:]}
    print(f"{label}: {summary.get('status')} in {seconds:.2f} s, phases {summary.get('timings_s', {})}",
          file=sys.stderr, flush=True)
    return Applied(label, seconds, p.returncode, summary)


def trace_files(run: Path) -> list[Path]:
    return sorted(run.glob(f"*/snapshots/.run/*/{TRACE}"))


def mark(run: Path, label: str, edge: str) -> None:
    """A line in every trace file, appended as the calls are: when this apply began and ended."""
    line = f"PROBE MARK {label} {edge} t={time.time():.4f}\n".encode()
    for path in trace_files(run):
        fd = os.open(path, os.O_WRONLY | os.O_APPEND)
        try:
            os.write(fd, line)
        finally:
            os.close(fd)


def traced_pids(path: Path) -> list[int]:
    return sorted({int(m["pid"]) for m in ARM.finditer(path.read_text(errors="replace"))})


HANDLER = re.compile(r"/engine/core/change/participant\.py:\d+ Participant\.on_\w+$")
"""The participant's handlers of a change's messages (``on_prepare``, ``on_execute``, ...): what a
process does for a change is under these; the rest of the thread's time is its loop waiting."""


def handlers(calls: list[Call]) -> list[Call]:
    return [h for call in calls for h in ([call] if HANDLER.search(call.name) else handlers(call.calls))]


def parse(text: str) -> dict[str, tuple[float, float, list[Call]]]:
    """Per marked apply: when it began and ended, and the participant's handlers that began in
    between, each with the traced calls under it. The file has a call when it returns, so callees
    come before their callers; by their start times and depths they nest again."""
    marks: dict[str, list[float]] = {}
    calls: list[Call] = []
    for line in text.splitlines():
        if (m := MARK.search(line)) is not None:
            marks.setdefault(m["label"], [0.0, 0.0])[m["edge"] == "end"] = float(m["t"])
        elif (c := CALL.search(line)) is not None:
            calls.append(Call(c["name"], int(c["depth"]), float(c["start"]), float(c["took"])))
    calls.sort(key=lambda c: (c.start, c.depth))
    out: dict[str, tuple[float, float, list[Call]]] = {}
    for label, (begin, end) in marks.items():
        roots: list[Call] = []
        open_calls: list[Call] = []
        for call in calls:
            if not begin <= call.start <= (end or float("inf")):
                continue
            while open_calls and (open_calls[-1].start + open_calls[-1].took <= call.start
                                  or open_calls[-1].depth >= call.depth):
                open_calls.pop()
            (open_calls[-1].calls if open_calls else roots).append(call)
            open_calls.append(call)
        out[label] = (begin, end, handlers(roots))
    return out


def flat(calls: list[Call]) -> list[Call]:
    return [c for call in calls for c in (call, *flat(call.calls))]


def tree(calls: list[Call], least: float, indent: int = 0) -> list[str]:
    """The calls of ``least`` seconds or more. One whose time is all one callee's takes no line of
    its own level: the callee is listed under it at the same indent."""
    lines: list[str] = []
    for call in calls:
        if call.took < least:
            continue
        lines.append(f"{'  ' * indent}{call.took:8.2f} s  (own {call.own:.2f})  {short(call.name)}")
        passes = len(call.calls) == 1 and call.calls[0].took >= 0.98 * call.took
        lines += tree(call.calls, least, indent if passes else indent + 1)
    return lines


def breakdown(label: str, begin: float, end: float, roots: list[Call], top: int, least: float) -> dict[str, Any]:
    own: dict[str, float] = {}
    times: Counter[str] = Counter()
    for call in flat(roots):
        own[short(call.name)] = own.get(short(call.name), 0.0) + call.own
        times[short(call.name)] += 1
    traced = sum(c.took for c in roots)
    return {"label": label, "wall_s": round(end - begin, 2) if end else None, "traced_s": round(traced, 2),
            "by_own_time": [{"where": where, "seconds": round(s, 2), "calls": times[where],
                             "share": round(s / traced, 3) if traced else 0.0} for where, s in sorted(own.items(), key=lambda kv: -kv[1])[:top]],
            "tree": tree(roots, least)}


def render(applied: list[Applied], processes: dict[str, list[dict[str, Any]]]) -> str:
    out = ["# Reload probe", "", "| apply | status | wall s | phases (s) | units loaded |", "|---|---|---:|---|---|"]
    for a in applied:
        loaded = {proc: done.get("loaded", []) for proc, done in a.summary.get("done", {}).items()}
        out.append(f"| {a.label} | {a.summary.get('status')} | {a.seconds:.2f} | "
                   f"{json.dumps(a.summary.get('timings_s', {}))} | {json.dumps(loaded)} |")
    for process, reloads in processes.items():
        for r in reloads:
            out += ["", f"## {process}, {r['label']}: {r['traced_s']} s in the participant's handlers, "
                        f"{r['wall_s']} s between the marks", "",
                    "By a call's own time (what its traced callees did not take):", "",
                    "| seconds | share | calls | where |", "|---:|---:|---:|---|"]
            out += [f"| {row['seconds']} | {row['share']:.0%} | {row['calls']} | `{row['where']}` |"
                    for row in r["by_own_time"]]
            out += ["", "The long calls, callers above their callees:", "", "```", *r["tree"], "```"]
    return "\n".join(out) + "\n"


def py_spy(pids: list[int], out: Path, label: str) -> list[subprocess.Popen[bytes]]:
    return [subprocess.Popen(["py-spy", "record", "--pid", str(pid), "--native", "--rate", "20", "--format",
                              "speedscope", "--output", str(out / f"py-spy-{label}-{pid}.json")],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) for pid in pids]


def main() -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--run", type=Path, default=Path("run/rsinfer"), help="the engine's run directory")
    ap.add_argument("--source", type=Path, default=REPO, help="the workspace the engine serves (restored at the end)")
    ap.add_argument("--inject", default="engine/kernels/reference/unit.py",
                    help="module that sets the hook: one the reloading thread imports again in the reload")
    ap.add_argument("--touch", default="engine/kernels/reference/ops.py",
                    help="module a comment is appended to for each measured reload (the defaults reload a kernel unit "
                         "every engine has, and core.plan with it; on the DS engine: engine/kernels/deepinfer/unit.py "
                         "and engine/kernels/deepinfer/mega.py)")
    ap.add_argument("--repeat", type=int, default=2, help="measured reloads")
    ap.add_argument("--threshold", type=float, default=0.05, help="seconds a call takes to be written down")
    ap.add_argument("--least", type=float, default=0.5, help="seconds a call takes to be in the printed tree")
    ap.add_argument("--window", type=float, default=900.0,
                    help="seconds after the last apply that imported it at which the hook takes itself off")
    ap.add_argument("--timeout", type=float, default=3600.0, help="seconds one apply may take")
    ap.add_argument("--top", type=int, default=15, help="rows of the table")
    ap.add_argument("--out", type=Path, help="where the report goes (default: <run>/reload-probe)")
    ap.add_argument("--py-spy", action="store_true", help="also record the traced processes with py-spy --native")
    args = ap.parse_args()
    run, source = args.run.resolve(), args.source.resolve()
    out: Path = (args.out or run / "reload-probe").resolve()
    out.mkdir(parents=True, exist_ok=True)
    control = control_address(run)
    if args.py_spy and shutil.which("py-spy") is None:
        raise SystemExit("--py-spy: py-spy is not on PATH")
    for stale in trace_files(run):  # an earlier probe's calls
        stale.unlink()

    applied: list[Applied] = []
    with tempfile.TemporaryDirectory(prefix="rsinfer-reload-probe-") as tmp:
        workspace = Path(tmp)
        build_workspace(source, workspace, args.inject, on=True, threshold=args.threshold, window=args.window)
        try:
            applied.append(apply(control, workspace, "install", args.timeout))
            files = trace_files(run)
            if applied[-1].code == 0 and not files:
                print(f"no process wrote {TRACE}: none imported {args.inject} in this apply", file=sys.stderr)
            pids = sorted({pid for path in files for pid in traced_pids(path)})
            for n in range(1, args.repeat + 1):
                if applied[-1].code != 0:
                    break
                with (workspace / args.touch).open("a", encoding="utf-8") as f:
                    f.write(f"# PROBE reload {n}\n")
                label = f"reload-{n}"
                recorders = py_spy(pids, out, label) if args.py_spy else []
                mark(run, label, "begin")
                applied.append(apply(control, workspace, label, args.timeout))
                mark(run, label, "end")
                for r in recorders:
                    r.send_signal(signal.SIGINT)
                for r in recorders:
                    r.wait(timeout=120)
            if applied[0].code == 0:
                build_workspace(source, workspace, args.inject, on=False, threshold=args.threshold, window=args.window)
                applied.append(apply(control, workspace, "uninstall", args.timeout))
        finally:
            applied.append(apply(control, source, "restore", args.timeout))

    before = applied[0].summary.get("identity", {}).get("old")
    after = applied[-1].summary.get("identity", {}).get("new")
    restored = applied[-1].code == 0 and before is not None and before == after
    processes: dict[str, list[dict[str, Any]]] = {}
    for path in trace_files(run):
        reloads = parse(path.read_text(errors="replace"))
        processes[path.parent.name] = [breakdown(label, begin, end, roots, args.top, args.least)
                                       for label, (begin, end, roots) in reloads.items()]
        shutil.copy(path, out / f"{path.parent.name}.trace")
    report = render(applied, processes)
    (out / "report.md").write_text(report, encoding="utf-8")
    (out / "report.json").write_text(json.dumps({
        "applied": [{"label": a.label, "seconds": round(a.seconds, 3), "code": a.code, "summary": a.summary}
                    for a in applied], "processes": processes, "restored": restored}, indent=1), encoding="utf-8")
    print(report)
    print(f"report and raw traces in {out}", file=sys.stderr)
    if not restored:
        print(f"the engine's identity is {after}, not {before} as before the probe: apply the workspace again",
              file=sys.stderr)
    return 0 if restored and all(a.code == 0 for a in applied) else 1


if __name__ == "__main__":
    sys.exit(main())
