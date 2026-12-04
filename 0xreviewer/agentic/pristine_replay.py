"""Deterministic replay of agent-proposed recipes in fresh, keyless E2B sandboxes."""

from __future__ import annotations

import json
import shlex
import time
from typing import Any

from .dynamic_models import (
    CompiledDynamicRecipe,
    DynamicClaimTier,
    DynamicWorkspace,
    PristineReplay,
    ReplayStep,
    RequiredEnvKind,
)
from ..eg.dynamic import DynamicEntry, dynamic_trace_shell_command, parse_dynamic_trace_output
from ..eg.sandbox_smoke import SandboxSmokeGrounder, _close_sandbox, _sandbox_class
from ..schema import Verdict


_STDIO_LIMIT = 8000


class PristineE2BReplayer:
    def __init__(self, *, timeout_s: int = 180) -> None:
        self.timeout_s = timeout_s

    def replay_all(
        self,
        compiled: tuple[CompiledDynamicRecipe, ...],
        workspace: DynamicWorkspace,
        *,
        exploration_diff_present: bool = False,
        on_event=None,
    ) -> tuple[PristineReplay, ...]:
        targets = {item.claim_id: item for item in workspace.targets}
        return tuple(
            self._replay_one(
                item,
                tier=targets[item.recipe.claim_id].tier,
                exploration_diff_present=exploration_diff_present,
                on_event=on_event,
            )
            for item in compiled
        )

    def _replay_one(
        self,
        compiled: CompiledDynamicRecipe,
        *,
        tier: DynamicClaimTier,
        exploration_diff_present: bool,
        on_event,
    ) -> PristineReplay:
        configured, detail, sandbox_cls = _sandbox_class()
        recipe = compiled.recipe
        if not configured or sandbox_cls is None:
            return _result(
                compiled,
                "unavailable",
                Verdict.INC,
                detail,
                repairability=exploration_diff_present,
            )
        sandbox = None
        steps: list[ReplayStep] = []
        repo_path = f"/home/user/repos/repo-{recipe.repo_index}"
        try:
            started = time.monotonic()
            sandbox = sandbox_cls.create(timeout=max(self.timeout_s * 3, 600))
            _emit(on_event, "pristine_sandbox_create", "completed", time.monotonic() - started, None)
            helper = SandboxSmokeGrounder(timeout_s=self.timeout_s)

            clone = helper._run_command(
                sandbox,
                "pristine_clone",
                _clone_command(compiled.canonical_url, recipe.repo_commit, repo_path),
            )
            steps.append(_step(clone))
            _emit_step(on_event, clone)
            if clone.exit_code != 0:
                return _result(
                    compiled,
                    "clone_failed",
                    Verdict.INC,
                    "failed to materialize the trusted commit in pristine E2B",
                    steps,
                    repairability=exploration_diff_present,
                )

            pin = helper._run_command(
                sandbox,
                "pin_check",
                (
                    f"test \"$(git -C {shlex.quote(repo_path)} rev-parse HEAD)\" = "
                    f"{shlex.quote(recipe.repo_commit)} && "
                    f"test -z \"$(git -C {shlex.quote(repo_path)} status --porcelain "
                    "--untracked-files=all)\""
                ),
            )
            steps.append(_step(pin))
            _emit_step(on_event, pin)
            if pin.exit_code != 0:
                return _result(
                    compiled,
                    "pin_mismatch",
                    Verdict.INC,
                    "pristine checkout did not match the compiler-owned pin",
                    steps,
                    repairability=exploration_diff_present,
                )

            install = helper._run_command(
                sandbox,
                "pristine_install",
                _install_command(compiled, repo_path),
            )
            steps.append(_step(install))
            _emit_step(on_event, install)
            if install.exit_code != 0:
                return _result(
                    compiled,
                    "setup_failed",
                    Verdict.INC,
                    "compiler-owned pristine installation failed",
                    steps,
                    repairability=exploration_diff_present,
                )

            action = recipe.action.model_dump(mode="json")
            action["type"] = recipe.action.type.value
            env = {
                item.name: _dummy_value(item.kind, name=item.name)
                for item in recipe.setup.required_env
            }
            trace_command = dynamic_trace_shell_command(
                repo_path=repo_path,
                entry=recipe.action.entry,
                dependencies=(recipe.import_name,),
                module=recipe.action.module,
                action=action,
                workdir=recipe.workdir,
                env=env,
            )
            trace_step = helper._run_command(
                sandbox,
                "pristine_trace",
                trace_command,
            )
            steps.append(_step(trace_step))
            _emit_step(on_event, trace_step)
            trace = parse_dynamic_trace_output(
                entry=DynamicEntry(
                    rel_path=recipe.action.entry,
                    module=recipe.action.module,
                    explicit=compiled.explicit_action,
                ),
                stdout=trace_step.stdout,
                stderr=trace_step.stderr,
                returncode=trace_step.exit_code,
            )
            clean = helper._run_command(
                sandbox,
                "source_clean_check",
                f"test -z \"$(git -C {shlex.quote(repo_path)} status --porcelain --untracked-files=all)\"",
            )
            steps.append(_step(clean))
            _emit_step(on_event, clean)
            source_clean = clean.exit_code == 0
            call = _matching(trace.events, recipe.import_name, "call")
            consume = _matching(trace.events, recipe.import_name, "consume")
            complete = (
                trace.status == "completed"
                and trace.action_status == "completed"
                and trace_step.exit_code == 0
            )
            verdict, status, rationale = classify_pristine_trace(
                tier=tier,
                call=call,
                consume=consume,
                complete=complete,
                explicit_action=compiled.explicit_action,
                source_clean=source_clean,
                trace_status=trace.status,
                action_status=trace.action_status,
                exception=trace.exception,
            )
            _emit(on_event, "pristine_replay", status, sum(item.duration_s for item in steps), rationale)
            return PristineReplay(
                claim_id=recipe.claim_id,
                plan_hash=compiled.plan_hash,
                repo_index=recipe.repo_index,
                repo_commit=recipe.repo_commit,
                status=status,
                action_status=trace.action_status,
                trace_status=trace.status,
                trace_events=trace.events,
                steps=tuple(steps),
                source_clean=source_clean,
                repairability=exploration_diff_present and verdict is not Verdict.SUP,
                verdict=verdict,
                rationale=rationale,
            )
        except Exception as exc:  # live E2B exceptions vary
            return _result(
                compiled,
                "unavailable",
                Verdict.INC,
                f"pristine E2B replay failed: {type(exc).__name__}: {exc}",
                steps,
                repairability=exploration_diff_present,
            )
        finally:
            if sandbox is not None:
                _close_sandbox(sandbox)


def _clone_command(url: str, commit: str, repo_path: str) -> str:
    parent = repo_path.rsplit("/", 1)[0]
    return " && ".join(
        (
            f"mkdir -p {shlex.quote(parent)}",
            f"git init {shlex.quote(repo_path)}",
            f"git -C {shlex.quote(repo_path)} remote add origin {shlex.quote(url)}",
            f"git -C {shlex.quote(repo_path)} fetch --depth 1 origin {shlex.quote(commit)}",
            f"git -C {shlex.quote(repo_path)} checkout --detach FETCH_HEAD",
        )
    )


def _install_command(compiled: CompiledDynamicRecipe, repo_path: str) -> str:
    recipe = compiled.recipe
    commands = ["python3 -m pip install --disable-pip-version-check --upgrade pip"]
    if recipe.setup.manifest_path:
        manifest = f"{repo_path}/{recipe.setup.manifest_path}"
        if recipe.setup.manifest_path.lower().endswith(".txt"):
            commands.append(f"python3 -m pip install -r {shlex.quote(manifest)}")
        elif recipe.setup.manifest_path.lower().endswith("pyproject.toml"):
            if not compiled.install_packages:
                raise ValueError("compiled pyproject manifest has no indexed dependencies")
            commands.append(
                "python3 -m pip install "
                + " ".join(shlex.quote(item) for item in compiled.install_packages)
            )
        else:
            raise ValueError("unsupported compiled manifest type")
    if recipe.setup.extra_packages:
        commands.append(
            "python3 -m pip install "
            + " ".join(shlex.quote(item) for item in recipe.setup.extra_packages)
        )
    return " && ".join(commands)


def _dummy_value(kind: RequiredEnvKind, *, name: str = "") -> str:
    if name.endswith("DATABASE_URL"):
        return "sqlite://"
    if kind is RequiredEnvKind.URL:
        return "http://127.0.0.1:9/0xreviewer"
    if kind is RequiredEnvKind.INTEGER:
        return "0"
    return "0xreviewer-dummy"


def _matching(events: tuple[dict[str, Any], ...], dependency: str, kind: str) -> dict | None:
    for event in events:
        path = str(event.get("path") or "")
        metadata_call = any(
            marker in path
            for marker in (".__file__", ".__path__", ".__spec__", ".__loader__")
        )
        if not metadata_call and event.get("kind") == kind and (
            path == dependency or path.startswith(dependency + ".")
        ):
            return event
    return None


def classify_pristine_trace(
    *,
    tier: DynamicClaimTier,
    call: dict[str, Any] | None,
    consume: dict[str, Any] | None,
    complete: bool,
    explicit_action: bool,
    source_clean: bool,
    trace_status: str,
    action_status: str | None,
    exception: str | None,
) -> tuple[Verdict, str, str]:
    """Apply the conservative verdict lattice to a deterministic pristine trace."""

    if not source_clean:
        return (
            Verdict.INC,
            "source_modified",
            "pristine replay modified the pinned repository; evidence rejected",
        )
    if call is not None and tier is DynamicClaimTier.DEPENDENCY_INVOCATION:
        return (
            Verdict.SUP,
            "call_observed",
            f"pristine trace observed dependency call {call.get('path')}",
        )
    if call is not None and complete and consume is not None:
        return (
            Verdict.SUP,
            "contribution_observed",
            "pristine trace observed dependency invocation and result consumption",
        )
    if call is not None:
        return (
            Verdict.PART,
            "call_observed_partial",
            "pristine trace observed dependency invocation, but complete behavioral "
            "contribution was not proven",
        )
    if complete and explicit_action:
        return (
            Verdict.CEM,
            "completed_no_call",
            "explicit pristine action completed without a matching dependency call",
        )
    return (
        Verdict.INC,
        "inconclusive",
        f"pristine replay was not decisive: trace={trace_status}; "
        f"action={action_status}; exception={exception or 'none'}",
    )


def _step(step: Any) -> ReplayStep:
    return ReplayStep(
        stage=step.stage,
        status=step.status,
        duration_s=step.duration_s,
        exit_code=step.exit_code,
        stdout=step.stdout[-_STDIO_LIMIT:],
        stderr=step.stderr[-_STDIO_LIMIT:],
    )


def _result(
    compiled: CompiledDynamicRecipe,
    status: str,
    verdict: Verdict,
    rationale: str,
    steps: list[ReplayStep] | None = None,
    *,
    repairability: bool = False,
) -> PristineReplay:
    recipe = compiled.recipe
    return PristineReplay(
        claim_id=recipe.claim_id,
        plan_hash=compiled.plan_hash,
        repo_index=recipe.repo_index,
        repo_commit=recipe.repo_commit,
        status=status,
        steps=tuple(steps or ()),
        repairability=repairability,
        verdict=verdict,
        rationale=rationale,
    )


def _emit(callback, stage: str, status: str, duration_s: float, detail: str | None) -> None:
    if callback is not None:
        callback(stage, status, duration_s, detail)


def _emit_step(callback, step: Any) -> None:
    detail = json.dumps(
        {
            "exit_code": step.exit_code,
            "stderr": step.stderr[-2000:],
            "stdout": step.stdout[-2000:],
        },
        ensure_ascii=False,
    )
    _emit(callback, step.stage, step.status, step.duration_s, detail)
