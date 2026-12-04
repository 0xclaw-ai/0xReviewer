"""Tests for explicitly adapted external LLM baselines."""

from __future__ import annotations

from importlib import import_module
import os
from pathlib import Path

_external_judges = import_module("0xreviewer.baselines.external_judges")
_readonly_agent = import_module("0xreviewer.baselines.readonly_agent")
_redacted_context = import_module("0xreviewer.baselines.redacted_context")
_schema = import_module("0xreviewer.schema")

AgentAsJudgeAdaptedBaseline = _external_judges.AgentAsJudgeAdaptedBaseline
AgentAsJudgeFullRepositoryBaseline = _external_judges.AgentAsJudgeFullRepositoryBaseline
CodeVisionaryAdaptedBaseline = _external_judges.CodeVisionaryAdaptedBaseline
CodeVisionaryFullRepositoryBaseline = _external_judges.CodeVisionaryFullRepositoryBaseline
build_readonly_repo_context = _readonly_agent.build_readonly_repo_context
build_redacted_repo_context = _redacted_context.build_redacted_repo_context
FakeBackend = import_module("0xreviewer.harness.backends").FakeBackend
make_judge = import_module("0xreviewer.harness.experiment").make_judge
repository_files = import_module("0xreviewer.repository_files").repository_files
Claim = _schema.Claim
ClaimType = _schema.ClaimType
Submission = _schema.Submission
Verdict = _schema.Verdict


def _submission(tmp_path) -> Submission:
    (tmp_path / "main.py").write_text(
        "from openai import OpenAI\nclient = OpenAI()\n",
        encoding="utf-8",
    )
    claim = Claim(
        id="claim-0",
        type=ClaimType.SDK,
        dependency="OpenAI",
        text="The application invokes OpenAI.",
    )
    return Submission(id="submission-0", repo_path=str(tmp_path), claims=(claim,))


def test_agent_as_judge_adaptation_uses_plan_then_decision(tmp_path) -> None:
    prompts: list[str] = []

    def script(prompt: str) -> str:
        prompts.append(prompt)
        if "final judge" in prompt:
            return "SUP\nmain.py imports and constructs the client."
        return "Inspect the import and constructor in main.py."

    submission = _submission(tmp_path)
    judge = AgentAsJudgeAdaptedBaseline(FakeBackend(script))

    verdict = judge.judge(submission, submission.claims[0])

    assert verdict.verdict is Verdict.SUP
    assert len(prompts) == 2


def test_codevisionary_adaptation_uses_three_stages(tmp_path) -> None:
    prompts: list[str] = []

    def script(prompt: str) -> str:
        prompts.append(prompt)
        if "negotiation stage" in prompt:
            return "PART\nThe constructor is visible but a demonstrated request is unresolved."
        if "repository-evidence agent" in prompt:
            return "main.py imports and constructs OpenAI; no request call is visible."
        return "Check both client construction and a provider request."

    submission = _submission(tmp_path)
    judge = CodeVisionaryAdaptedBaseline(FakeBackend(script))

    verdict = judge.judge(submission, submission.claims[0])

    assert verdict.verdict is Verdict.PART
    assert len(prompts) == 3


def test_experiment_factory_registers_new_judges() -> None:
    backend = FakeBackend()

    assert make_judge("always_sup", backend=backend).id == "always_sup"
    assert make_judge("eg_evidence_survey", backend=backend).id == "eg_evidence_survey"
    assert make_judge("agent_as_judge_adapted", backend=backend).id == (
        "agent_as_judge_adapted"
    )
    assert make_judge("codevisionary_adapted", backend=backend).id == (
        "codevisionary_adapted"
    )
    assert make_judge("agent_as_judge_full_repository", backend=backend).id == (
        "agent_as_judge_full_repository"
    )
    assert make_judge("codevisionary_full_repository", backend=backend).id == (
        "codevisionary_full_repository"
    )


def test_agent_as_judge_full_repository_uses_three_stages(tmp_path) -> None:
    prompts: list[str] = []

    def script(prompt: str) -> str:
        prompts.append(prompt)
        if "FINAL CLAIM JUDGE" in prompt:
            return "SUP\nmain.py constructs the client."
        if "EVIDENCE COLLECTION" in prompt:
            return "main.py contains `client = OpenAI()`."
        return "Read the entry file and check the constructor."

    submission = _submission(tmp_path)
    verdict = AgentAsJudgeFullRepositoryBaseline(FakeBackend(script)).judge(
        submission, submission.claims[0]
    )

    assert verdict.verdict is Verdict.SUP
    assert len(prompts) == 3
    assert "client = OpenAI()" in prompts[1]


def test_codevisionary_full_repository_uses_three_independent_judges(tmp_path) -> None:
    prompts: list[str] = []

    def script(prompt: str) -> str:
        prompts.append(prompt)
        if "CONSENSUS STAGE" in prompt:
            return "PART\nConstruction is visible but request execution is unresolved."
        if "INDEPENDENT JUDGE" in prompt:
            return "PART\nThe repository constructs a client but no request is shown."
        if "FULL REPOSITORY EVIDENCE" in prompt:
            return "main.py constructs OpenAI; no request call is visible."
        return "Require construction and a provider request."

    submission = _submission(tmp_path)
    verdict = CodeVisionaryFullRepositoryBaseline(FakeBackend(script)).judge(
        submission, submission.claims[0]
    )

    assert verdict.verdict is Verdict.PART
    assert len(prompts) == 6
    assert sum("INDEPENDENT JUDGE" in prompt for prompt in prompts) == 3


def test_full_context_preserves_code_literals_but_removes_credentials(tmp_path) -> None:
    submission = _submission(tmp_path)
    (tmp_path / "main.py").write_text(
        "API_KEY = 'sk-example-secret-value-1234567890'\n"
        "model = 'public-model-name'\n"
        "client.responses.create(model=model, input='hello')\n",
        encoding="utf-8",
    )

    context = build_readonly_repo_context(submission, submission.claims[0])

    assert "sk-example-secret-value" not in context.text
    assert "[REDACTED]" in context.text
    assert "public-model-name" in context.text
    assert "input='hello'" in context.text


def test_redacted_context_excludes_literals_and_secret_values(tmp_path) -> None:
    secret = "private-token-value-123"
    submission = _submission(tmp_path)
    (tmp_path / "main.py").write_text(
        "from openai import OpenAI\n"
        f"API_KEY = '{secret}'\n"
        "client = OpenAI(api_key=API_KEY)\n"
        "client.responses.create(model='private-model-name', input='private-input')\n",
        encoding="utf-8",
    )

    context = build_redacted_repo_context(submission)

    assert secret not in context.text
    assert "private-model-name" not in context.text
    assert "private-input" not in context.text
    assert "openai" in context.text
    assert "client.responses.create" in context.text


def test_repository_walk_prunes_before_descent_and_survives_inaccessible_subtree(
    tmp_path, monkeypatch
) -> None:
    (tmp_path / "README.md").write_text("project", encoding="utf-8")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "main.py").write_text("print('ok')", encoding="utf-8")

    def fake_walk(root, *, topdown, onerror, followlinks):
        assert Path(root) == tmp_path
        assert topdown is True
        assert followlinks is False
        children = ["node_modules", "src"]
        yield str(tmp_path), children, ["README.md"]
        assert children == ["src"]
        onerror(FileNotFoundError("host cannot represent skipped subtree"))
        yield str(tmp_path / "src"), [], ["main.py"]

    monkeypatch.setattr(os, "walk", fake_walk)

    files = repository_files(tmp_path, skip_dirs={"node_modules"})

    assert [path.relative_to(tmp_path).as_posix() for path in files] == [
        "README.md",
        "src/main.py",
    ]
