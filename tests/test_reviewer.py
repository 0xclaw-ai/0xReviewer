from __future__ import annotations

from importlib import import_module
from pathlib import Path

_reviewer = import_module("0xreviewer.reviewer")
_schema = import_module("0xreviewer.schema")

EvidenceLevel = import_module("0xreviewer.eg.repository_survey").EvidenceLevel
quorum_supports = _reviewer.quorum_supports
verify_claim = _reviewer.verify_claim
Claim = _schema.Claim
ClaimType = _schema.ClaimType
Submission = _schema.Submission
Verdict = _schema.Verdict


def _case(tmp_path: Path, source: str, *, anchor: str | None = None) -> tuple[Submission, Claim]:
    (tmp_path / "main.py").write_text(source, encoding="utf-8")
    submission = Submission(
        id="synthetic",
        repo_path=str(tmp_path),
        meta={"entry_points": ["main.py"], "evidence_scope": "module"},
    )
    claim = Claim(
        id="claim",
        type=ClaimType.SDK,
        dependency="fakedep",
        text="The demonstrated action uses the dependency.",
        demo_anchor=anchor,
    )
    return submission, claim


def test_complete_route_with_invocation_is_supported(tmp_path: Path) -> None:
    submission, claim = _case(tmp_path, "import fakedep\nfakedep.run()\n")
    assert verify_claim(submission, claim).verdict.verdict is Verdict.SUP


def test_complete_route_without_invocation_authorizes_cem(tmp_path: Path) -> None:
    submission, claim = _case(tmp_path, "import fakedep\nvalue = 1\n")
    assert verify_claim(submission, claim).verdict.verdict is Verdict.CEM


def test_missing_callable_target_fails_closed(tmp_path: Path) -> None:
    submission, claim = _case(tmp_path, "def other():\n    return 1\n", anchor="demo")
    submission.meta["evidence_scope"] = "callable"
    receipt = verify_claim(submission, claim)
    assert receipt.verdict.verdict is Verdict.INC
    assert receipt.survey is None


def test_quorum_is_integer_and_deterministic() -> None:
    assert quorum_supports((EvidenceLevel.REPO_INVOKED,))
    assert quorum_supports(
        (EvidenceLevel.REPO_INVOKED, EvidenceLevel.REPO_INVOKED, EvidenceLevel.MISSING)
    )
    assert not quorum_supports(
        (EvidenceLevel.REPO_INVOKED, EvidenceLevel.PRESENT, EvidenceLevel.MISSING)
    )
