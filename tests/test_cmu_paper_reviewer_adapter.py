from __future__ import annotations

from importlib import import_module

_cmu_paper_reviewer = import_module("0xreviewer.baselines.cmu_paper_reviewer")
_schema = import_module("0xreviewer.schema")

CMUPaperReviewerCEMAdapter = _cmu_paper_reviewer.CMUPaperReviewerCEMAdapter
FakeBackend = import_module("0xreviewer.harness.backends").FakeBackend
make_judge = import_module("0xreviewer.harness.experiment").make_judge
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
        demo_anchor="main.py",
        text="The application invokes OpenAI on the demonstrated path.",
    )
    return Submission(
        id="submission-0",
        pitch="The application uses OpenAI.",
        readme="Run main.py.",
        repo_path=str(tmp_path),
        claims=(claim,),
    )


def test_cmu_reviewer_adapter_uses_review_then_decision(tmp_path) -> None:
    prompts: list[str] = []

    def script(prompt: str) -> str:
        prompts.append(prompt)
        if "decision editor" in prompt:
            return "PART\nThe import and client binding are visible, but no request is invoked."
        return (
            "## Item 1: Invocation is not demonstrated\n"
            "#### Claim\nOnly client construction is visible.\n"
            "#### Evidence\nmain.py constructs OpenAI but makes no request.\n"
            "#### Concrete Action Item\nRun a request from main.py."
        )

    submission = _submission(tmp_path)
    verdict = CMUPaperReviewerCEMAdapter(FakeBackend(script)).judge(
        submission, submission.claims[0]
    )

    assert verdict.verdict is Verdict.PART
    assert len(prompts) == 2
    assert "client = OpenAI()" in prompts[0]
    assert "Invocation is not demonstrated" in prompts[1]


def test_cmu_reviewer_adapter_fails_closed_without_artifact(tmp_path) -> None:
    calls = 0

    def script(prompt: str) -> str:
        nonlocal calls
        calls += 1
        return "CEM"

    claim = Claim(
        id="claim-0",
        type=ClaimType.SDK,
        dependency="OpenAI",
        text="The application invokes OpenAI.",
    )
    submission = Submission(id="submission-0", claims=(claim,))

    verdict = CMUPaperReviewerCEMAdapter(FakeBackend(script)).judge(submission, claim)

    assert verdict.verdict is Verdict.INC
    assert calls == 0


def test_experiment_factory_registers_cmu_reviewer_adapter() -> None:
    judge = make_judge("cmu_paper_reviewer_cem_adapter", backend=FakeBackend())

    assert judge.id == "cmu_paper_reviewer_cem_adapter"
