"""Deterministic dynamic invocation evidence for Python entry points.

``DynamicGrounder`` runs a repository entry point in a temporary copy of the repository,
inside a child Python process with a small import/call tracer. The tracer replaces only the
claimed dependency with a recording proxy, records whether it is called, and blocks network
and child-process escape hatches. It installs nothing and never asks a language model. The
bounded E2B reviewer compiles its actions into the same tracer through
``dynamic_trace_shell_command``.

Conservative verdict rule:
- observed runtime call to the claimed dependency -> SUP
- every attempted entry point completed and no call was observed -> CEM
- missing entry point, crash, timeout, no trace, or unsupported repo shape -> INC
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import shutil
import shlex
import subprocess
import sys
import tempfile
from typing import Any

from ..schema import Claim, ClaimVerdict, Evidence, EvidenceKind, Submission, Verdict

_SKIP_DIRS = {
    ".git",
    "__pycache__",
    "venv",
    ".venv",
    "env",
    "node_modules",
    "build",
    "dist",
    ".tox",
    ".cache",
    ".pytest_cache",
    ".ruff_cache",
    ".mypy_cache",
}
_ENTRY_BASENAMES = {"main.py", "app.py", "__main__.py", "run.py", "server.py"}
_TRACE_PREFIX = "0XREVIEWER_DYNAMIC_TRACE="
DYNAMIC_DIAGNOSTIC_PREFIX = "dynamic_diagnostic="

REASON_OBSERVED_CALL = "observed_call"
REASON_COMPLETED_NO_CALL = "completed_no_call"
REASON_ENTRY_CRASHED = "entry_crashed"
REASON_NO_PYTHON_ENTRY = "no_python_entry"
REASON_NO_CANONICAL_CANDIDATE = "no_canonical_candidate"
REASON_AMBIGUOUS_CANDIDATE = "ambiguous_candidate"
REASON_ENTRY_NOT_EXPLICIT = "entry_not_explicit"
REASON_INSTRUMENTATION_FAILED = "instrumentation_failed"
REASON_TIMEOUT = "timeout"
REASON_UNSUPPORTED_STACK = "unsupported_stack"


@dataclass(frozen=True)
class DynamicEntry:
    rel_path: str
    module: str | None = None
    explicit: bool = False


@dataclass(frozen=True)
class DynamicTrace:
    entry: DynamicEntry
    status: str
    returncode: int | None
    events: tuple[dict[str, Any], ...]
    stdout: str
    stderr: str
    exception: str | None = None
    startup_status: str | None = None
    action_status: str | None = None


class DynamicGrounder:
    """Run Python entry points and decide whether a dependency is invoked at runtime."""

    def __init__(self, *, timeout_s: float = 5.0, max_entries: int = 3) -> None:
        self.timeout_s = timeout_s
        self.max_entries = max_entries

    @property
    def backbone_id(self) -> str:
        return "dynamic:python-import-proxy"

    def ground(self, submission: Submission, claim: Claim) -> ClaimVerdict:
        if not submission.repo_path:
            return self._inc(
                claim,
                "no repository to execute",
                reason=REASON_UNSUPPORTED_STACK,
            )
        repo = Path(submission.repo_path)
        if not repo.is_dir():
            return self._inc(
                claim,
                f"repository path not found: {repo}",
                reason=REASON_UNSUPPORTED_STACK,
            )

        entries = _entries(repo, submission)
        if not entries:
            if _has_python_files(repo):
                return self._inc(
                    claim,
                    "no Python entry point found for dynamic run",
                    reason=REASON_NO_PYTHON_ENTRY,
                )
            return self._inc(
                claim,
                "no Python files found for dynamic run",
                reason=REASON_UNSUPPORTED_STACK,
            )

        with tempfile.TemporaryDirectory(prefix="0xreviewer-dyn-") as tmp:
            sandbox = Path(tmp) / "repo"
            _copy_repo(repo, sandbox)
            traces = [
                _run_entry(
                    sandbox,
                    entry,
                    claim.dependency,
                    timeout_s=self.timeout_s,
                )
                for entry in entries[: self.max_entries]
            ]

        for trace in traces:
            call = _first_matching_event(trace.events, claim.dependency, kind="call")
            if call is not None:
                return self._sup(claim, trace, call)

        if all(trace.status == "completed" for trace in traces):
            entry_list = ", ".join(trace.entry.rel_path for trace in traces)
            if len(traces) != 1 or not traces[0].entry.explicit:
                return self._inc(
                    claim,
                    (
                        "dynamic run completed without an observed call, but the demonstrated "
                        "Python entry was inferred or ambiguous; absence cannot become CEM"
                    ),
                    reason=REASON_ENTRY_NOT_EXPLICIT,
                )
            return self._cem(
                claim,
                pointer=entry_list,
                detail=(
                    f"entry point(s) completed under dynamic tracing, but "
                    f"'{claim.dependency}' was not invoked"
                ),
                reason=REASON_COMPLETED_NO_CALL,
            )

        detail = "; ".join(_trace_status(trace) for trace in traces)
        return self._inc(
            claim,
            f"dynamic run could not confirm absence: {detail}",
            reason=_reason_from_traces(traces),
        )

    def _sup(self, claim: Claim, trace: DynamicTrace, event: dict[str, Any]) -> ClaimVerdict:
        path = str(event.get("path", claim.dependency))
        detail = (
            f"observed runtime call to '{path}' while executing {trace.entry.rel_path}; "
            f"status={trace.status}"
        )
        return ClaimVerdict(
            claim_id=claim.id,
            verdict=Verdict.SUP,
            rung="dynamic",
            evidence=(
                Evidence(
                    kind=EvidenceKind.TRACE_SPAN,
                    pointer=trace.entry.rel_path,
                    detail=dynamic_diagnostic_detail(
                        reason=REASON_OBSERVED_CALL,
                        detail=detail,
                        candidate=claim.dependency,
                        verdict=Verdict.SUP.value,
                        scope="candidate",
                        entries=(trace.entry.rel_path,),
                    ),
                ),
            ),
            rationale=detail,
        )

    def _cem(
        self,
        claim: Claim,
        *,
        pointer: str,
        detail: str,
        reason: str,
    ) -> ClaimVerdict:
        return ClaimVerdict(
            claim_id=claim.id,
            verdict=Verdict.CEM,
            rung="dynamic",
            evidence=(
                Evidence(
                    kind=EvidenceKind.DYNAMIC,
                    pointer=pointer,
                    detail=dynamic_diagnostic_detail(
                        reason=reason,
                        detail=detail,
                        candidate=claim.dependency,
                        verdict=Verdict.CEM.value,
                        scope="candidate",
                        entries=tuple(item.strip() for item in pointer.split(",") if item.strip()),
                    ),
                ),
            ),
            rationale=detail,
        )

    def _inc(self, claim: Claim, detail: str, *, reason: str) -> ClaimVerdict:
        return ClaimVerdict(
            claim_id=claim.id,
            verdict=Verdict.INC,
            rung="dynamic",
            evidence=(
                Evidence(
                    kind=EvidenceKind.DYNAMIC,
                    pointer="",
                    detail=dynamic_diagnostic_detail(
                        reason=reason,
                        detail=detail,
                        candidate=claim.dependency,
                        verdict=Verdict.INC.value,
                        scope="candidate",
                    ),
                ),
            ),
            rationale=detail,
        )


def _entries(repo: Path, submission: Submission) -> tuple[DynamicEntry, ...]:
    declared = submission.meta.get("entry_points")
    if declared:
        entries = []
        for item in declared:
            rel = Path(item).as_posix()
            if (repo / rel).is_file() and rel.endswith(".py"):
                entries.append(
                    DynamicEntry(rel_path=rel, module=_module_name(repo, rel), explicit=True)
                )
        return tuple(entries)

    found: list[DynamicEntry] = []
    for path in sorted(repo.rglob("*.py")):
        if not _analyzable(repo, path):
            continue
        rel = path.relative_to(repo).as_posix()
        if path.name in _ENTRY_BASENAMES:
            found.append(DynamicEntry(rel_path=rel, module=_module_name(repo, rel)))
    return tuple(found)


def _module_name(repo: Path, rel_path: str) -> str | None:
    path = repo / rel_path
    parts = path.with_suffix("").relative_to(repo).parts
    if not parts or not all(part.isidentifier() for part in parts):
        return None
    package_parts: list[str] = []
    current = path.parent
    while current != repo and (current / "__init__.py").is_file():
        package_parts.append(current.name)
        current = current.parent
    if not package_parts:
        return None
    return ".".join((*reversed(package_parts), parts[-1]))


def _analyzable(repo: Path, path: Path) -> bool:
    return not (set(path.relative_to(repo).parts) & _SKIP_DIRS)


def _has_python_files(repo: Path) -> bool:
    return any(path.is_file() and _analyzable(repo, path) for path in repo.rglob("*.py"))


def _copy_repo(src: Path, dst: Path) -> None:
    def ignore(_dir: str, names: list[str]) -> set[str]:
        return set(names) & _SKIP_DIRS

    shutil.copytree(src, dst, ignore=ignore)


def _run_entry(
    sandbox: Path,
    entry: DynamicEntry,
    dep: str,
    *,
    timeout_s: float,
) -> DynamicTrace:
    config = {
        "repo": str(sandbox),
        "entry": entry.rel_path,
        "module": entry.module,
        "deps": [dep],
    }
    env = {
        "OXREVIEWER_DYNAMIC_CONFIG": json.dumps(config),
        "PYTHONIOENCODING": "utf-8",
    }
    # An entirely empty environment prevents the Python runtime itself from starting reliably
    # on Windows (for example, ``asyncio`` may fail while importing ``_overlapped``).  Preserve
    # only non-secret OS bootstrap variables; provider credentials and user configuration remain
    # deliberately absent from the traced child.
    for name in ("SYSTEMROOT", "WINDIR", "COMSPEC", "TEMP", "TMP", "SystemDrive"):
        if value := os.environ.get(name):
            env[name] = value
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-B", "-c", _TRACER],
            cwd=sandbox,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        return DynamicTrace(
            entry=entry,
            status="timeout",
            returncode=None,
            events=(),
            stdout=exc.stdout or "",
            stderr=exc.stderr or "",
        )

    report = _extract_report(proc.stdout)
    if report is None:
        return DynamicTrace(
            entry=entry,
            status="no_trace",
            returncode=proc.returncode,
            events=(),
            stdout=proc.stdout,
            stderr=proc.stderr,
        )
    return DynamicTrace(
        entry=entry,
        status=str(report.get("status", "unknown")),
        returncode=proc.returncode,
        events=tuple(report.get("events", ())),
        stdout=proc.stdout,
        stderr=proc.stderr,
        exception=report.get("exception"),
        startup_status=report.get("startup_status"),
        action_status=report.get("action_status"),
    )


def _extract_report(stdout: str) -> dict[str, Any] | None:
    for line in reversed(stdout.splitlines()):
        if line.startswith(_TRACE_PREFIX):
            return json.loads(line.removeprefix(_TRACE_PREFIX))
    return None


def dynamic_trace_shell_command(
    *,
    repo_path: str,
    entry: str,
    dependency: str | None = None,
    dependencies: tuple[str, ...] = (),
    module: str | None = None,
    action: dict[str, Any] | None = None,
    workdir: str | None = None,
    env: dict[str, str] | None = None,
) -> str:
    """Build the deterministic proxy-trace command used by E2B verification."""
    selected_dependencies = dependencies or ((dependency,) if dependency else ())
    if not selected_dependencies:
        raise ValueError("dynamic trace requires at least one dependency candidate")
    config = json.dumps(
        {
            "repo": repo_path,
            "entry": entry,
            "module": module,
            "deps": list(selected_dependencies),
            "action": action,
            "workdir": workdir,
            "env": env or {},
        },
        sort_keys=True,
    )
    return (
        f"OXREVIEWER_DYNAMIC_CONFIG={shlex.quote(config)} "
        f"python3 -I -B -c {shlex.quote(_TRACER)}"
    )


def parse_dynamic_trace_output(
    *,
    entry: DynamicEntry,
    stdout: str,
    stderr: str,
    returncode: int | None,
) -> DynamicTrace:
    """Parse one proxy-tracer process result into the shared trace representation."""
    report = _extract_report(stdout)
    if report is None:
        return DynamicTrace(
            entry=entry,
            status="no_trace",
            returncode=returncode,
            events=(),
            stdout=stdout,
            stderr=stderr,
        )
    return DynamicTrace(
        entry=entry,
        status=str(report.get("status", "unknown")),
        returncode=returncode,
        events=tuple(report.get("events", ())),
        stdout=stdout,
        stderr=stderr,
        exception=report.get("exception"),
        startup_status=report.get("startup_status"),
        action_status=report.get("action_status"),
    )


def _first_matching_event(
    events: tuple[dict[str, Any], ...],
    dep: str,
    *,
    kind: str,
) -> dict[str, Any] | None:
    for event in events:
        if event.get("kind") != kind:
            continue
        path = str(event.get("path", ""))
        if path == dep or path.startswith(dep + "."):
            return event
    return None


def _trace_status(trace: DynamicTrace) -> str:
    detail = f"{trace.entry.rel_path}={trace.status}"
    if trace.exception:
        detail += f"({trace.exception})"
    return detail


def _reason_from_traces(traces: list[DynamicTrace]) -> str:
    if any(trace.status == "timeout" for trace in traces):
        return REASON_TIMEOUT
    return REASON_ENTRY_CRASHED


def dynamic_diagnostic_detail(
    *,
    reason: str,
    detail: str,
    candidate: str | None = None,
    verdict: str | None = None,
    scope: str = "row",
    entries: tuple[str, ...] = (),
    extra: dict[str, Any] | None = None,
) -> str:
    payload = {
        "candidate": candidate,
        "detail": detail,
        "entries": list(entries),
        "reason": reason,
        "scope": scope,
        "verdict": verdict,
    }
    if extra:
        payload.update(extra)
    return DYNAMIC_DIAGNOSTIC_PREFIX + json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
    )


def parse_dynamic_diagnostic_detail(detail: str | None) -> dict[str, Any] | None:
    if not detail or not detail.startswith(DYNAMIC_DIAGNOSTIC_PREFIX):
        return None
    raw = detail.removeprefix(DYNAMIC_DIAGNOSTIC_PREFIX)
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        return None
    return parsed


_TRACER = r'''
import asyncio
import builtins
import inspect
import json
import os
import runpy
import socket
import subprocess
import sys
import traceback
import types

TRACE_PREFIX = "0XREVIEWER_DYNAMIC_TRACE="
CONFIG = json.loads(os.environ["OXREVIEWER_DYNAMIC_CONFIG"])
DEPS = tuple(CONFIG["deps"])
EVENTS = []
ORIGINAL_IMPORT = builtins.__import__


def record(kind, path, detail=None):
    EVENTS.append({"kind": kind, "path": path, "detail": detail})


def blocked(*args, **kwargs):
    raise RuntimeError("blocked by 0xReviewer dynamic sandbox")


ORIGINAL_SOCKET = socket.socket


class BlockedSocket(ORIGINAL_SOCKET):
    """Remain class-compatible for asyncio/HTTP imports while denying outbound connections."""

    def connect(self, *args, **kwargs):
        raise RuntimeError("network blocked by 0xReviewer dynamic sandbox")

    def connect_ex(self, *args, **kwargs):
        raise RuntimeError("network blocked by 0xReviewer dynamic sandbox")

    def sendto(self, *args, **kwargs):
        raise RuntimeError("network blocked by 0xReviewer dynamic sandbox")

    def sendmsg(self, *args, **kwargs):
        raise RuntimeError("network blocked by 0xReviewer dynamic sandbox")


socket.socket = BlockedSocket
socket.create_connection = blocked
subprocess.Popen = blocked
subprocess.run = blocked
os.system = blocked
os.popen = blocked
for process_name in (
    "execl", "execle", "execlp", "execlpe", "execv", "execve", "execvp", "execvpe",
    "fork", "forkpty", "posix_spawn", "posix_spawnp",
    "spawnl", "spawnle", "spawnlp", "spawnlpe", "spawnv", "spawnve", "spawnvp", "spawnvpe",
):
    if hasattr(os, process_name):
        setattr(os, process_name, blocked)


class ProxyValue:
    def __init__(self, path):
        self._path = path

    def _consume(self, operation):
        if "()" in self._path:
            record("consume", self._path, operation)

    def __getattr__(self, name):
        self._consume("getattr")
        path = self._path + "." + name
        record("getattr", path)
        return ProxyValue(path)

    def __call__(self, *args, **kwargs):
        record("call", self._path)
        route_decorator = any(
            marker in self._path
            for marker in (".get()", ".post()", ".put()", ".patch()", ".delete()")
        )
        if route_decorator and len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]
        return ProxyValue(self._path + "()")

    def __getitem__(self, key):
        self._consume("getitem")
        return ProxyValue(self._path + "[" + repr(key) + "]")

    def __iter__(self):
        self._consume("iter")
        return iter(())

    def __bool__(self):
        self._consume("bool")
        return True

    def __len__(self):
        self._consume("len")
        return 0

    def __str__(self):
        self._consume("str")
        return "<0xReviewerProxy " + self._path + ">"

    def __repr__(self):
        return str(self)

    def __await__(self):
        self._consume("await")

        async def resolved():
            return ProxyValue(self._path + ".awaited")

        return resolved().__await__()


class ProxyModule(types.ModuleType):
    def __init__(self, name):
        super().__init__(name)
        self.__path__ = []
        self.__all__ = []
        self.__file__ = "<0xreviewer-proxy:" + name + ">"

    def __getattr__(self, name):
        path = self.__name__ + "." + name
        record("getattr", path)
        return ProxyValue(path)


def ensure_proxy_module(name):
    parts = name.split(".")
    current = None
    dotted = ""
    for part in parts:
        dotted = part if not dotted else dotted + "." + part
        module = sys.modules.get(dotted)
        if module is None:
            module = ProxyModule(dotted)
            sys.modules[dotted] = module
        if current is not None:
            setattr(current, part, module)
        current = module
    return sys.modules[name]


def should_proxy(name, fromlist):
    fromlist = tuple(item for item in (fromlist or ()) if item != "*")
    for dep in DEPS:
        root = dep.split(".", 1)[0]
        if name == root and fromlist:
            for item in fromlist:
                child = root + "." + item
                if child == dep or dep.startswith(child + ".") or child.startswith(dep + "."):
                    return True
            continue
        if name == dep or name.startswith(dep + ".") or dep.startswith(name + "."):
            return True
        if name == root:
            for item in fromlist:
                child = root + "." + item
                if child == dep or dep.startswith(child + "."):
                    return True
    return False


def traced_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level == 0 and should_proxy(name, fromlist):
        record("import", name)
        for dep in DEPS:
            if dep == name or dep.startswith(name + ".") or name.startswith(dep + "."):
                dep_root = dep.split(".", 1)[0]
                if "." in dep and dep_root not in sys.modules:
                    try:
                        ORIGINAL_IMPORT(dep_root)
                    except ImportError:
                        pass
                ensure_proxy_module(dep if "." in dep else name)
        ensure_proxy_module(name)
        if fromlist:
            return sys.modules[name]
        return sys.modules[name.split(".", 1)[0]]
    return ORIGINAL_IMPORT(name, globals, locals, fromlist, level)


builtins.__import__ = traced_import

repo = CONFIG["repo"]
entry = CONFIG["entry"]
module = CONFIG.get("module")
action = CONFIG.get("action") or {"type": "script_main"}
for env_name, env_value in (CONFIG.get("env") or {}).items():
    os.environ[env_name] = env_value
sys.path.insert(0, repo)
entry_path = entry if os.path.isabs(entry) else os.path.join(repo, entry)
entry_dir = os.path.dirname(os.path.abspath(entry_path))
if entry_dir not in sys.path:
    sys.path.insert(0, entry_dir)
workdir = CONFIG.get("workdir") or "."
workdir_path = os.path.join(repo, workdir)
if workdir_path not in sys.path:
    sys.path.insert(0, workdir_path)
os.chdir(workdir_path)
sys.argv = [entry]
status = "completed"
exception = None
startup_status = "not_started"
action_status = "not_started"

try:
    run_name = "__main__" if action["type"] == "script_main" else "__0xreviewer_startup__"
    if module:
        namespace = runpy.run_module(module, run_name=run_name, alter_sys=True)
    else:
        namespace = runpy.run_path(entry, run_name=run_name)
    startup_status = "completed"
    if action["type"] == "module_startup":
        action_status = "startup_only"
    elif action["type"] == "script_main":
        action_status = "completed"
    elif action["type"] == "python_call":
        callable_path = action["callable"]
        pieces = callable_path.split(".")
        target = namespace.get(pieces[0])
        if target is None:
            target = namespace[pieces[-1]]
            pieces = pieces[-1:]
        for piece in pieces[1:]:
            target = getattr(target, piece)
        result = target(*(action.get("args") or ()), **(action.get("kwargs") or {}))
        if inspect.isawaitable(result):
            asyncio.run(result)
        action_status = "completed"
    elif action["type"] == "asgi_request":
        from starlette.testclient import TestClient
        app = namespace[action.get("app_name") or "app"]
        request_kwargs = {}
        if action.get("payload") is not None:
            request_kwargs["json"] = action["payload"]
        with TestClient(app) as client:
            response = client.request(action["method"], action["route"], **request_kwargs)
            _ = response.status_code
            _ = response.content
        action_status = "completed"
    else:
        raise RuntimeError("unsupported bounded action type")
except SystemExit as exc:
    code = exc.code
    if code not in (None, 0):
        status = "exception"
        exception = "SystemExit(" + repr(code) + ")"
except BaseException as exc:
    status = "exception"
    if startup_status == "completed" and action_status == "not_started":
        action_status = "failed"
    exception = type(exc).__name__ + ": " + str(exc)
    traceback.print_exc(limit=5)
finally:
    report = {
        "status": status,
        "startup_status": startup_status,
        "action_status": action_status,
        "exception": exception,
        "events": EVENTS,
    }
    print(TRACE_PREFIX + json.dumps(report, sort_keys=True))
'''
