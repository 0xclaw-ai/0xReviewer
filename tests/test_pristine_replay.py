"""Offline contract tests for the autonomous E2B pristine replay boundary."""

from __future__ import annotations

from importlib import import_module
import json

import pytest

_dynamic_models = import_module("0xreviewer.agentic.dynamic_models")
_sandbox_smoke = import_module("0xreviewer.eg.sandbox_smoke")

CompiledDynamicRecipe = _dynamic_models.CompiledDynamicRecipe
DynamicActionRecipe = _dynamic_models.DynamicActionRecipe
DynamicActionType = _dynamic_models.DynamicActionType
DynamicClaimTier = _dynamic_models.DynamicClaimTier
DynamicVerificationRecipe = _dynamic_models.DynamicVerificationRecipe
PristineE2BReplayer = import_module("0xreviewer.agentic.pristine_replay").PristineE2BReplayer
SandboxSmokeGrounder = _sandbox_smoke.SandboxSmokeGrounder
SmokeStep = _sandbox_smoke.SmokeStep
Verdict = import_module("0xreviewer.schema").Verdict


class _FakeSandbox:
    @classmethod
    def create(cls, *, timeout: int) -> _FakeSandbox:
        assert timeout >= 600
        return cls()

    def kill(self) -> None:
        return None


def _compiled() -> CompiledDynamicRecipe:
    recipe = DynamicVerificationRecipe(
        claim_id="claim-0",
        repo_index=0,
        repo_commit="1" * 40,
        import_name="fakedep",
        package_name="fakedep",
        action=DynamicActionRecipe(
            type=DynamicActionType.SCRIPT_MAIN,
            entry="main.py",
        ),
    )
    return CompiledDynamicRecipe(
        recipe=recipe,
        canonical_url="https://github.com/example/project",
        explicit_action=True,
        plan_hash="plan-0",
    )


def _trace_stdout(events: list[dict[str, str]]) -> str:
    payload = {
        "status": "completed",
        "startup_status": "completed",
        "action_status": "completed",
        "events": events,
        "exception": None,
    }
    return "0XREVIEWER_DYNAMIC_TRACE=" + json.dumps(payload, sort_keys=True)


def _run(
    monkeypatch: pytest.MonkeyPatch,
    *,
    events: list[dict[str, str]],
    source_clean: bool,
):
    monkeypatch.setattr(
        "0xreviewer.agentic.pristine_replay._sandbox_class",
        lambda: (True, "fake sandbox configured", _FakeSandbox),
    )

    def fake_command(
        self: SandboxSmokeGrounder,
        sandbox: _FakeSandbox,
        stage: str,
        script: str,
    ) -> SmokeStep:
        del self, sandbox
        exit_code = 1 if stage == "source_clean_check" and not source_clean else 0
        stdout = _trace_stdout(events) if stage == "pristine_trace" else ""
        return SmokeStep(
            stage=stage,
            command=script,
            exit_code=exit_code,
            duration_s=0.01,
            stdout=stdout,
            status="completed" if exit_code == 0 else "failed",
        )

    monkeypatch.setattr(SandboxSmokeGrounder, "_run_command", fake_command)
    return PristineE2BReplayer(timeout_s=30)._replay_one(
        _compiled(),
        tier=DynamicClaimTier.DEPENDENCY_INVOCATION,
        exploration_diff_present=False,
        on_event=None,
    )


def test_pristine_replay_observed_call_is_sup(monkeypatch: pytest.MonkeyPatch) -> None:
    replay = _run(
        monkeypatch,
        events=[{"kind": "call", "path": "fakedep.run"}],
        source_clean=True,
    )

    assert replay.status == "call_observed"
    assert replay.verdict is Verdict.SUP
    assert replay.source_clean is True


def test_pristine_replay_completed_no_call_is_cem(monkeypatch: pytest.MonkeyPatch) -> None:
    replay = _run(
        monkeypatch,
        events=[{"kind": "import", "path": "fakedep"}],
        source_clean=True,
    )

    assert replay.status == "completed_no_call"
    assert replay.verdict is Verdict.CEM
    assert replay.source_clean is True


def test_pristine_replay_modified_source_is_inc(monkeypatch: pytest.MonkeyPatch) -> None:
    replay = _run(
        monkeypatch,
        events=[{"kind": "call", "path": "fakedep.run"}],
        source_clean=False,
    )

    assert replay.status == "source_modified"
    assert replay.verdict is Verdict.INC
    assert replay.source_clean is False
