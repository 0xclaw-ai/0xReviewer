"""E2B-style sandbox smoke runner for repository runnability.

This rung answers only whether a project can be cloned, installed, and started in an
isolated sandbox. It deliberately does not turn runnability into claim support: every
claim-level verdict remains INC until a later invocation trace links runtime behavior to
the claimed dependency.
"""

from __future__ import annotations

from dataclasses import dataclass
import importlib
import os
import shlex
import time
from typing import Any

from .dynamic import dynamic_diagnostic_detail
from ..schema import Claim, ClaimVerdict, Evidence, EvidenceKind, Submission, Verdict

REASON_SANDBOX_RUNNABLE = "sandbox_runnable"
REASON_CLONE_FAILED = "clone_failed"
REASON_INSTALL_FAILED = "install_failed"
REASON_RUN_FAILED = "run_failed"
REASON_NO_RUN_ENTRY = "no_run_entry"
REASON_TIMEOUT = "timeout"
REASON_UNSUPPORTED_STACK = "unsupported_stack"
REASON_SANDBOX_UNCONFIGURED = "sandbox_unconfigured"

_DEFAULT_REPO_PATH = "/home/user/repo"
_DEFAULT_TIMEOUT_SECONDS = 150
_DEFAULT_CANDIDATE_TIMEOUT_SECONDS = 60
_DEFAULT_LOCAL_INSTALL_TIMEOUT_SECONDS = 45
_DEFAULT_MAX_CANDIDATES = 3
_STDIO_LIMIT = 4000
_SMOKE_WINDOW_SECONDS = 10


@dataclass(frozen=True)
class SmokeStep:
    stage: str
    command: str
    exit_code: int | None
    duration_s: float
    stdout: str = ""
    stderr: str = ""
    status: str = "unknown"
    detail: str | None = None

    def to_payload(self) -> dict[str, Any]:
        return {
            "command": self.command,
            "detail": self.detail,
            "duration_s": round(self.duration_s, 3),
            "exit_code": self.exit_code,
            "stage": self.stage,
            "status": self.status,
            "stderr": _truncate(self.stderr),
            "stdout": _truncate(self.stdout),
        }


class SandboxSmokeGrounder:
    """Run a repo smoke test in E2B when configured, otherwise emit diagnostic INC."""

    def __init__(
        self,
        *,
        timeout_s: int | None = None,
        repo_path: str = _DEFAULT_REPO_PATH,
        template_id: str | None = None,
    ) -> None:
        self.timeout_s = timeout_s or _env_int("E2B_TIMEOUT_SECONDS", _DEFAULT_TIMEOUT_SECONDS)
        self.request_timeout_s = self.timeout_s + 30
        self.sandbox_timeout_s = max(self.timeout_s * 4, 300)
        self.candidate_timeout_s = _env_int(
            "E2B_CANDIDATE_TIMEOUT_SECONDS",
            _DEFAULT_CANDIDATE_TIMEOUT_SECONDS,
        )
        self.local_install_timeout_s = _env_int(
            "E2B_LOCAL_INSTALL_TIMEOUT_SECONDS",
            _DEFAULT_LOCAL_INSTALL_TIMEOUT_SECONDS,
        )
        self.max_candidates = _env_int("E2B_MAX_CANDIDATES", _DEFAULT_MAX_CANDIDATES)
        self.local_install_enabled = _env_bool("E2B_LOCAL_INSTALL", False)
        self.repo_path = repo_path
        self.template_id = template_id or os.environ.get("E2B_TEMPLATE_ID") or None

    @property
    def backbone_id(self) -> str:
        return "dynamic:e2b-smoke-v0"

    def ground(self, submission: Submission, claim: Claim) -> ClaimVerdict:
        repo_url = _repo_url(submission)
        if not repo_url:
            return self._inc(
                claim,
                reason=REASON_UNSUPPORTED_STACK,
                detail="no repository URL available for sandbox clone",
                repo_url=None,
            )

        configured, detail, sandbox_cls = _sandbox_class()
        if not configured or sandbox_cls is None:
            return self._inc(
                claim,
                reason=REASON_SANDBOX_UNCONFIGURED,
                detail=detail,
                repo_url=repo_url,
            )

        sandbox = None
        steps: list[SmokeStep] = []
        try:
            sandbox = self._create_sandbox(sandbox_cls)
            clone_step = self._clone_repo(sandbox, repo_url)
            steps.append(clone_step)
            if clone_step.status != "completed":
                return self._inc(
                    claim,
                    reason=REASON_CLONE_FAILED,
                    detail="sandbox repository clone failed",
                    repo_url=repo_url,
                    steps=steps,
                )

            install_step = self._run_command(sandbox, "install", _install_script(self.repo_path))
            steps.append(install_step)
            if install_step.exit_code == 42:
                return self._inc(
                    claim,
                    reason=REASON_UNSUPPORTED_STACK,
                    detail="no supported install manifest found in sandbox repo",
                    repo_url=repo_url,
                    steps=steps,
                )
            if install_step.exit_code == 124:
                return self._inc(
                    claim,
                    reason=REASON_TIMEOUT,
                    detail="sandbox install timed out",
                    repo_url=repo_url,
                    steps=steps,
                )
            if install_step.exit_code != 0:
                return self._inc(
                    claim,
                    reason=REASON_INSTALL_FAILED,
                    detail="sandbox install command failed",
                    repo_url=repo_url,
                    steps=steps,
                )

            run_step = self._run_command(
                sandbox,
                "run",
                _run_script(
                    self.repo_path,
                    candidate_timeout_s=self.candidate_timeout_s,
                    local_install_enabled=self.local_install_enabled,
                    local_install_timeout_s=self.local_install_timeout_s,
                    max_candidates=self.max_candidates,
                ),
            )
            steps.append(run_step)
            if run_step.exit_code == 0 or _has_runnable_signal(run_step):
                return self._inc(
                    claim,
                    reason=REASON_SANDBOX_RUNNABLE,
                    detail="repository cloned, installed, and produced a runnable smoke signal",
                    repo_url=repo_url,
                    steps=steps,
                )
            if run_step.exit_code == 42:
                return self._inc(
                    claim,
                    reason=REASON_UNSUPPORTED_STACK,
                    detail="no supported run command found in sandbox repo",
                    repo_url=repo_url,
                    steps=steps,
                )
            if run_step.exit_code == 43 or _has_no_run_entry_signal(run_step):
                return self._inc(
                    claim,
                    reason=REASON_NO_RUN_ENTRY,
                    detail="no runnable entry point or script found in sandbox repo",
                    repo_url=repo_url,
                    steps=steps,
                )
            if run_step.exit_code == 124:
                return self._inc(
                    claim,
                    reason=REASON_TIMEOUT,
                    detail="sandbox run command timed out before readiness",
                    repo_url=repo_url,
                    steps=steps,
                )
            if run_step.exit_code != 0:
                return self._inc(
                    claim,
                    reason=REASON_RUN_FAILED,
                    detail="sandbox run command failed",
                    repo_url=repo_url,
                    steps=steps,
                )

        except Exception as exc:  # pragma: no cover - exercised only with live E2B failures
            return self._inc(
                claim,
                reason=REASON_SANDBOX_UNCONFIGURED,
                detail=f"sandbox execution failed: {type(exc).__name__}: {exc}",
                repo_url=repo_url,
                steps=steps,
            )
        finally:
            if sandbox is not None:
                _close_sandbox(sandbox)

    def _create_sandbox(self, sandbox_cls: type[Any]) -> Any:
        if self.template_id:
            for kwargs in (
                {"template": self.template_id, "timeout": self.sandbox_timeout_s},
                {"template_id": self.template_id, "timeout": self.sandbox_timeout_s},
            ):
                try:
                    return sandbox_cls.create(**kwargs)
                except TypeError:
                    continue
        return sandbox_cls.create(timeout=self.sandbox_timeout_s)

    def _clone_repo(self, sandbox: Any, repo_url: str) -> SmokeStep:
        start = time.monotonic()
        command = f"git.clone({repo_url!r}, path={self.repo_path!r}, depth=1)"
        try:
            sandbox.git.clone(
                repo_url,
                path=self.repo_path,
                depth=1,
                timeout=self.timeout_s,
                request_timeout=self.request_timeout_s,
            )
            return SmokeStep(
                stage="clone",
                command=command,
                exit_code=0,
                duration_s=time.monotonic() - start,
                status="completed",
            )
        except TimeoutError:
            raise
        except Exception as exc:  # pragma: no cover - live E2B path
            return SmokeStep(
                stage="clone",
                command=command,
                exit_code=1,
                duration_s=time.monotonic() - start,
                stderr=f"{type(exc).__name__}: {exc}",
                status="failed",
            )

    def _run_command(self, sandbox: Any, stage: str, script: str) -> SmokeStep:
        wrapped = f"timeout {int(self.timeout_s)} bash -lc {shlex.quote(script)}"
        start = time.monotonic()
        try:
            result = sandbox.commands.run(
                wrapped,
                timeout=self.request_timeout_s,
                request_timeout=self.request_timeout_s,
            )
        except TimeoutError:
            raise
        except Exception as exc:  # pragma: no cover - live E2B path
            return _exception_step(stage, wrapped, start, exc)
        exit_code = _result_exit_code(result)
        return SmokeStep(
            stage=stage,
            command=wrapped,
            exit_code=exit_code,
            duration_s=time.monotonic() - start,
            stdout=str(_result_attr(result, "stdout") or ""),
            stderr=str(_result_attr(result, "stderr", "error") or ""),
            status="completed" if exit_code == 0 else "failed",
        )

    def _inc(
        self,
        claim: Claim,
        *,
        reason: str,
        detail: str,
        repo_url: str | None,
        steps: list[SmokeStep] | None = None,
    ) -> ClaimVerdict:
        payload = {
            "repo_url": repo_url,
            "candidate_timeout_s": self.candidate_timeout_s,
            "local_install_enabled": self.local_install_enabled,
            "local_install_timeout_s": self.local_install_timeout_s,
            "max_candidates": self.max_candidates,
            "sandbox_backend": "e2b",
            "steps": [step.to_payload() for step in (steps or [])],
            "timeout_s": self.timeout_s,
        }
        if self.template_id:
            payload["template_id"] = self.template_id
        return ClaimVerdict(
            claim_id=claim.id,
            verdict=Verdict.INC,
            rung="dynamic",
            evidence=(
                Evidence(
                    kind=EvidenceKind.DYNAMIC,
                    pointer=repo_url or "",
                    detail=dynamic_diagnostic_detail(
                        reason=reason,
                        detail=detail,
                        candidate=None,
                        verdict=Verdict.INC.value,
                        scope="row",
                        extra=payload,
                    ),
                ),
            ),
            rationale=detail,
        )


def _sandbox_class() -> tuple[bool, str, type[Any] | None]:
    if not os.environ.get("E2B_API_KEY"):
        return False, "E2B_API_KEY is not configured", None
    try:
        module = importlib.import_module("e2b")
    except ImportError as exc:
        return False, f"e2b SDK is not installed: {exc}", None
    sandbox_cls = getattr(module, "Sandbox", None)
    if sandbox_cls is None:
        return False, "e2b SDK does not expose Sandbox", None
    return True, "E2B sandbox configured", sandbox_cls


def _repo_url(submission: Submission) -> str | None:
    value = submission.meta.get("repo_url")
    if isinstance(value, str) and value.strip():
        return value.split(";")[0].strip()
    return None


def _install_script(repo_path: str) -> str:
    return _script(
        repo_path,
        r"""
set -e
cd __REPO_PATH__

select_node_dir() {
  python3 <<'PY'
import json
from pathlib import Path

root = Path(".")
skip = {"node_modules", ".git", ".next", ".nuxt", "dist", "build", "coverage"}
script_order = ("build", "start", "dev", "preview")
name_bonus = {"app", "apps", "web", "client", "frontend", "site", "demo", "src"}
candidates = []
for package_json in [root / "package.json", *root.glob("**/package.json")]:
    if any(part in skip for part in package_json.parts):
        continue
    try:
        data = json.loads(package_json.read_text(encoding="utf-8"))
    except Exception:
        continue
    scripts = data.get("scripts") if isinstance(data.get("scripts"), dict) else {}
    deps = any(data.get(key) for key in ("dependencies", "devDependencies", "peerDependencies"))
    workspaces = bool(data.get("workspaces"))
    has_script = any(name in scripts for name in script_order)
    rel = package_json.parent
    depth = len(rel.parts) if rel != root else 0
    bonus = 1 if any(part.lower() in name_bonus for part in rel.parts) else 0
    root_bonus = 1 if workspaces or rel == root else 0
    if has_script or deps or workspaces:
        candidates.append((root_bonus, has_script, bonus, -depth, rel.as_posix() or "."))
if candidates:
    print(max(candidates)[-1])
PY
}

select_python_dir() {
  python3 <<'PY'
from pathlib import Path

root = Path(".")
skip = {"node_modules", ".git", ".venv", "venv", "__pycache__", "dist", "build"}
candidates = []
for marker in ("requirements.txt", "pyproject.toml"):
    for path in [root / marker, *root.glob(f"**/{marker}")]:
        if any(part in skip for part in path.parts):
            continue
        rel = path.parent
        depth = len(rel.parts) if rel != root else 0
        candidates.append((-depth, rel.as_posix() or "."))
if candidates:
    print(max(candidates)[-1])
PY
}

install_node() {
  project_dir="$1"
  cd "$project_dir"
  echo "0xReviewer: install_dir=$(pwd)"
  ensure_node_runtime
  corepack enable >/dev/null 2>&1 || true
  package_manager=$(node <<'NODE'
const fs = require('fs');
const pkg = JSON.parse(fs.readFileSync('package.json', 'utf8'));
const text = JSON.stringify(pkg);
const manager = String(pkg.packageManager || '');
if (fs.existsSync('pnpm-lock.yaml') || manager.startsWith('pnpm') || text.includes('workspace:')) {
  console.log('pnpm');
} else if (fs.existsSync('yarn.lock') || manager.startsWith('yarn')) {
  console.log('yarn');
} else {
  console.log('npm');
}
NODE
)
  echo "0xReviewer: package_manager=$package_manager"
  if [ "$package_manager" = "pnpm" ]; then
    corepack prepare pnpm@latest --activate >/dev/null 2>&1 || npm install -g pnpm
    pnpm install --no-frozen-lockfile
  elif [ "$package_manager" = "yarn" ]; then
    corepack prepare yarn@stable --activate >/dev/null 2>&1 || npm install -g yarn
    yarn install --immutable || yarn install --frozen-lockfile || yarn install
  elif [ -f package-lock.json ]; then
    npm ci || npm install
  else
    npm install
  fi
}

ensure_node_runtime() {
  if ! command -v node >/dev/null 2>&1; then
    return 0
  fi
  node_ok=$(node <<'NODE'
const [major, minor] = process.versions.node.split('.').map(Number);
console.log((major > 20 || (major === 20 && minor >= 19)) ? 'yes' : 'no');
NODE
)
  if [ "$node_ok" = "yes" ]; then
    node -v
    return 0
  fi
  echo "0xReviewer: node_upgrade_attempt from $(node -v) to 22"
  npm install -g n >/tmp/0xreviewer-node-upgrade.log 2>&1 && n 22 >>/tmp/0xreviewer-node-upgrade.log 2>&1 || true
  export PATH="/usr/local/bin:$PATH"
  hash -r || true
  node -v || cat /tmp/0xreviewer-node-upgrade.log || true
}

node_dir=$(select_node_dir)
if [ -n "$node_dir" ] && [ -f "$node_dir/package.json" ]; then
  install_node "$node_dir"
elif python_dir=$(select_python_dir) && [ -n "$python_dir" ]; then
  cd "$python_dir"
  echo "0xReviewer: install_dir=$(pwd)"
  if [ -f requirements.txt ]; then
  python3 -m pip install -r requirements.txt
  elif [ -f pyproject.toml ]; then
  python3 -m pip install .
  fi
else
  echo "0xReviewer: no supported install manifest"
  exit 42
fi
""",
    )


def _run_script(
    repo_path: str,
    *,
    candidate_timeout_s: int,
    local_install_enabled: bool,
    local_install_timeout_s: int,
    max_candidates: int,
) -> str:
    return _script(
        repo_path,
        r"""
set -e
cd __REPO_PATH__

list_node_candidates() {
  python3 <<'PY'
import json
from pathlib import Path

root = Path(".")
skip = {"node_modules", ".git", ".next", ".nuxt", "dist", "build", "coverage"}
script_order = ("build", "start", "dev", "preview")
name_bonus = {"app", "apps", "web", "client", "frontend", "site", "demo", "src"}
candidates = []
for package_json in [root / "package.json", *root.glob("**/package.json")]:
    if any(part in skip for part in package_json.parts):
        continue
    try:
        data = json.loads(package_json.read_text(encoding="utf-8"))
    except Exception:
        continue
    scripts = data.get("scripts") if isinstance(data.get("scripts"), dict) else {}
    for index, script in enumerate(script_order):
        if script not in scripts:
            continue
        rel = package_json.parent
        depth = len(rel.parts) if rel != root else 0
        bonus = 1 if any(part.lower() in name_bonus for part in rel.parts) else 0
        root_bonus = 1 if rel == root else 0
        candidates.append((root_bonus, bonus, -depth, -index, rel.as_posix() or ".", script))
for item in sorted(candidates, reverse=True)[:__MAX_CANDIDATES__]:
    print(item[4] + "\t" + item[5])
PY
}

list_python_entries() {
  python3 <<'PY'
from pathlib import Path

root = Path(".")
skip = {"node_modules", ".git", ".venv", "venv", "__pycache__", "dist", "build"}
names = ("main.py", "app.py", "run.py", "server.py")
candidates = []
for path in root.glob("**/*.py"):
    if path.name not in names or any(part in skip for part in path.parts):
        continue
    depth = len(path.parts)
    server_bonus = 1 if path.name in {"app.py", "server.py"} else 0
    candidates.append((server_bonus, -depth, path.as_posix()))
for item in sorted(candidates, reverse=True)[:__MAX_CANDIDATES__]:
    print(item[-1])
PY
}

ensure_node_runtime() {
  if ! command -v node >/dev/null 2>&1; then
    return 0
  fi
  node_ok=$(node <<'NODE'
const [major, minor] = process.versions.node.split('.').map(Number);
console.log((major > 20 || (major === 20 && minor >= 19)) ? 'yes' : 'no');
NODE
)
  if [ "$node_ok" = "yes" ]; then
    node -v
    return 0
  fi
  echo "0xReviewer: node_upgrade_attempt from $(node -v) to 22"
  npm install -g n >/tmp/0xreviewer-node-upgrade.log 2>&1 && n 22 >>/tmp/0xreviewer-node-upgrade.log 2>&1 || true
  export PATH="/usr/local/bin:$PATH"
  hash -r || true
  node -v || cat /tmp/0xreviewer-node-upgrade.log || true
}

package_manager_for_current_dir() {
  node <<'NODE'
const fs = require('fs');
const path = require('path');
let dir = process.cwd();
let selected = 'npm';
while (true) {
  const pkgPath = path.join(dir, 'package.json');
  let pkg = {};
  if (fs.existsSync(pkgPath)) {
    try {
      pkg = JSON.parse(fs.readFileSync(pkgPath, 'utf8'));
    } catch {}
  }
  const text = JSON.stringify(pkg);
  const manager = String(pkg.packageManager || '');
  if (fs.existsSync(path.join(dir, 'pnpm-lock.yaml')) || manager.startsWith('pnpm') || text.includes('workspace:')) {
    selected = 'pnpm';
    break;
  }
  if (fs.existsSync(path.join(dir, 'yarn.lock')) || manager.startsWith('yarn')) {
    selected = 'yarn';
    break;
  }
  const parent = path.dirname(dir);
  if (parent === dir) break;
  dir = parent;
}
console.log(selected);
NODE
}

local_install_for_current_dir() {
  package_manager="$1"
  echo "0xReviewer: local_install_attempt dir=$(pwd) manager=$package_manager"
  if [ "$package_manager" = "pnpm" ]; then
    timeout __LOCAL_INSTALL_TIMEOUT__ pnpm install --no-frozen-lockfile
  elif [ "$package_manager" = "yarn" ]; then
    timeout __LOCAL_INSTALL_TIMEOUT__ yarn install --immutable || timeout __LOCAL_INSTALL_TIMEOUT__ yarn install --frozen-lockfile || timeout __LOCAL_INSTALL_TIMEOUT__ yarn install
  elif [ -f package-lock.json ]; then
    timeout __LOCAL_INSTALL_TIMEOUT__ npm ci || timeout __LOCAL_INSTALL_TIMEOUT__ npm install
  else
    timeout __LOCAL_INSTALL_TIMEOUT__ npm install
  fi
}

has_build_signal() {
  candidate_dir="$1"
  log="$2"
  if [ -d "$candidate_dir/dist" ] || [ -d "$candidate_dir/build" ] || [ -d "$candidate_dir/.next" ] || [ -d "$candidate_dir/out" ] || [ -d "$candidate_dir/.svelte-kit" ] || [ -f "$candidate_dir/public/index.js" ] || [ -f "$candidate_dir/public/index.html" ]; then
    if grep -Eiq "(built|compiled|done in|generated|dist/|build/|\\.next|public/index|✓|success)" "$log"; then
      return 0
    fi
  fi
  return 1
}

has_command_missing_signal() {
  log="$1"
  grep -Eiq "(sh: .*: not found|command not found|[[:space:]][A-Za-z0-9_-]+: not found)" "$log"
}

has_hard_resource_signal() {
  log="$1"
  grep -Eiq "(killed|exit code 137|heap out of memory|last few gcs|allocation failed|bus error|segmentation fault)" "$log"
}

run_node_candidate() {
  candidate_dir="$1"
  script="$2"
  cd __REPO_PATH__
  cd "$candidate_dir"
  echo "0xReviewer: run_dir=$(pwd)"
  ensure_node_runtime
  package_manager=$(package_manager_for_current_dir)
  if [ "$package_manager" = "pnpm" ]; then
    runner="pnpm"
  elif [ "$package_manager" = "yarn" ]; then
    runner="yarn"
  else
    runner="npm run"
  fi
  echo "0xReviewer: run_candidate=$candidate_dir script=$script manager=$package_manager"
  log="/tmp/0xreviewer-smoke-$(echo "$candidate_dir-$script" | tr '/ ' '__').log"
  if [ "$script" = "build" ]; then
    timeout __CANDIDATE_TIMEOUT__ $runner build > "$log" 2>&1
    build_code=$?
    if [ "$build_code" = "0" ]; then
      echo "0xReviewer: build smoke succeeded for $candidate_dir"
      head -c 4000 "$log" || true
      exit 0
    fi
    if has_build_signal "$(pwd)" "$log"; then
      echo "0xReviewer: build artifact smoke succeeded for $candidate_dir"
      head -c 4000 "$log" || true
      exit 0
    fi
    if [ "$build_code" = "124" ]; then
      echo "0xReviewer: candidate timeout for $candidate_dir script=$script"
      cat "$log" || true
      exit 124
    fi
    if [ "__LOCAL_INSTALL_ENABLED__" = "1" ] && has_command_missing_signal "$log"; then
      local_install_for_current_dir "$package_manager" > /tmp/0xreviewer-local-install.log 2>&1 || true
      cat /tmp/0xreviewer-local-install.log || true
      if timeout __CANDIDATE_TIMEOUT__ $runner build > "$log" 2>&1; then
        echo "0xReviewer: build smoke succeeded after local install for $candidate_dir"
        head -c 4000 "$log" || true
        exit 0
      fi
      if has_build_signal "$(pwd)" "$log"; then
        echo "0xReviewer: build artifact smoke succeeded after local install for $candidate_dir"
        head -c 4000 "$log" || true
        exit 0
      fi
    fi
    if has_hard_resource_signal "$log"; then
      echo "0xReviewer: resource fast-fail for $candidate_dir script=$script"
      cat "$log" || true
      exit 124
    fi
    cat "$log" || true
    return 1
  fi
  timeout __CANDIDATE_TIMEOUT__ $runner "$script" > "$log" 2>&1 &
  pid=$!
  sleep __SMOKE_WINDOW__
  if kill -0 "$pid" >/dev/null 2>&1; then
    echo "0xReviewer: app smoke succeeded for $candidate_dir script=$script"
    head -c 4000 "$log" || true
    kill "$pid" >/dev/null 2>&1 || true
    exit 0
  fi
  if [ "__LOCAL_INSTALL_ENABLED__" = "1" ] && has_command_missing_signal "$log"; then
    local_install_for_current_dir "$package_manager" > /tmp/0xreviewer-local-install.log 2>&1 || true
    cat /tmp/0xreviewer-local-install.log || true
    timeout __CANDIDATE_TIMEOUT__ $runner "$script" > "$log" 2>&1 &
    pid=$!
    sleep __SMOKE_WINDOW__
    if kill -0 "$pid" >/dev/null 2>&1; then
      echo "0xReviewer: app smoke succeeded after local install for $candidate_dir script=$script"
      head -c 4000 "$log" || true
      kill "$pid" >/dev/null 2>&1 || true
      exit 0
    fi
  fi
  if has_hard_resource_signal "$log"; then
    echo "0xReviewer: resource fast-fail for $candidate_dir script=$script"
    cat "$log" || true
    exit 124
  fi
  cat "$log" || true
  return 1
}

candidate_file=/tmp/0xreviewer-node-candidates.txt
list_node_candidates > "$candidate_file"
node_candidate_seen=0
if [ -s "$candidate_file" ]; then
  node_candidate_seen=1
  while IFS="$(printf '\t')" read -r node_dir script; do
    [ -n "$node_dir" ] || continue
    run_node_candidate "$node_dir" "$script" || true
  done < "$candidate_file"
fi

entry_file=/tmp/0xreviewer-python-entries.txt
list_python_entries > "$entry_file"
if [ ! -s "$entry_file" ]; then
  if [ "$node_candidate_seen" = "1" ]; then
    exit 1
  fi
  echo "0xReviewer: no runnable entry point or package script"
  exit 43
fi

while IFS= read -r entry; do
  [ -n "$entry" ] || continue
  cd __REPO_PATH__
  echo "0xReviewer: python_candidate=$entry"
  case "$entry" in
    *app.py|*server.py)
      python3 "$entry" > /tmp/0xreviewer-smoke.log 2>&1 &
      pid=$!
      sleep __SMOKE_WINDOW__
      if kill -0 "$pid" >/dev/null 2>&1; then
        echo "0xReviewer: Python entry $entry stayed alive for smoke window"
        head -c 4000 /tmp/0xreviewer-smoke.log || true
        kill "$pid" >/dev/null 2>&1 || true
        exit 0
      fi
      cat /tmp/0xreviewer-smoke.log || true
      ;;
    *)
      if python3 "$entry"; then
        echo "0xReviewer: Python script $entry completed"
        exit 0
      fi
      ;;
  esac
done < "$entry_file"
exit 1
""",
        candidate_timeout_s=candidate_timeout_s,
        local_install_enabled=local_install_enabled,
        local_install_timeout_s=local_install_timeout_s,
        max_candidates=max_candidates,
    )


def _result_attr(result: Any, *names: str) -> Any:
    for name in names:
        if isinstance(result, dict) and name in result:
            return result[name]
        if hasattr(result, name):
            return getattr(result, name)
    return None


def _exception_step(stage: str, command: str, start: float, exc: Exception) -> SmokeStep:
    exit_code = _exception_exit_code(exc)
    stdout = str(_result_attr(exc, "stdout") or "")
    stderr = str(_result_attr(exc, "stderr", "error") or "")
    detail = f"{type(exc).__name__}: {exc}"
    if not stderr:
        stderr = detail
    return SmokeStep(
        stage=stage,
        command=command,
        exit_code=exit_code,
        duration_s=time.monotonic() - start,
        stdout=stdout,
        stderr=stderr,
        status="timeout" if exit_code == 124 else "failed",
        detail=detail,
    )


def _exception_exit_code(exc: Exception) -> int:
    if _is_timeout_exception(exc):
        return 124
    value = _result_attr(exc, "exit_code", "exitCode", "returncode", "return_code")
    if value is None:
        return 1
    try:
        return int(value)
    except (TypeError, ValueError):
        return 1


def _has_runnable_signal(step: SmokeStep) -> bool:
    text = f"{step.stdout}\n{step.stderr}"
    signals = (
        "0xReviewer: app smoke succeeded",
        "0xReviewer: build smoke succeeded",
        "0xReviewer: build artifact smoke succeeded",
        "0xReviewer: Python entry",
        "0xReviewer: Python script",
    )
    return any(signal in text for signal in signals)


def _has_no_run_entry_signal(step: SmokeStep) -> bool:
    text = f"{step.stdout}\n{step.stderr}".lower()
    signals = (
        "no runnable entry point or package script",
        "no runnable package.json script",
        "no runnable python entry point",
    )
    return any(signal in text for signal in signals)


def _result_exit_code(result: Any) -> int:
    value = _result_attr(result, "exit_code", "exitCode", "returncode", "return_code")
    if value is None:
        return 1 if _result_attr(result, "error") else 0
    try:
        return int(value)
    except (TypeError, ValueError):
        return 1


def _close_sandbox(sandbox: Any) -> None:
    for method_name in ("kill", "close"):
        method = getattr(sandbox, method_name, None)
        if callable(method):
            try:
                method()
            except Exception:
                pass
            return


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _is_timeout_exception(exc: Exception) -> bool:
    text = f"{type(exc).__name__}: {exc}".lower()
    return (
        "timeout" in text
        or "deadline exceeded" in text
        or "context deadline exceeded" in text
    )


def _script(
    repo_path: str,
    body: str,
    *,
    candidate_timeout_s: int | None = None,
    local_install_enabled: bool | None = None,
    local_install_timeout_s: int | None = None,
    max_candidates: int | None = None,
) -> str:
    return (
        body.replace("__REPO_PATH__", shlex.quote(repo_path))
        .replace("__SMOKE_WINDOW__", str(_SMOKE_WINDOW_SECONDS))
        .replace(
            "__CANDIDATE_TIMEOUT__",
            str(candidate_timeout_s or _DEFAULT_CANDIDATE_TIMEOUT_SECONDS),
        )
        .replace(
            "__LOCAL_INSTALL_ENABLED__",
            "1" if local_install_enabled else "0",
        )
        .replace(
            "__LOCAL_INSTALL_TIMEOUT__",
            str(local_install_timeout_s or _DEFAULT_LOCAL_INSTALL_TIMEOUT_SECONDS),
        )
        .replace("__MAX_CANDIDATES__", str(max_candidates or _DEFAULT_MAX_CANDIDATES))
    )


def _truncate(value: str) -> str:
    if len(value) <= _STDIO_LIMIT:
        return value
    return value[:_STDIO_LIMIT] + "...<truncated>"
