"""Regression tests for fail-closed JS/TS candidate aggregation."""

from __future__ import annotations

from importlib import import_module

_schema = import_module("0xreviewer.schema")

JSStaticBaseline = import_module("0xreviewer.baselines.js_static").JSStaticBaseline
Claim = _schema.Claim
ClaimType = _schema.ClaimType
Submission = _schema.Submission
Verdict = _schema.Verdict


def _submission(tmp_path, dependency: str) -> Submission:
    (tmp_path / "index.js").write_text("console.log('no provider import');\n", encoding="utf-8")
    return Submission(
        id="js-candidate-test",
        repo_path=str(tmp_path),
        claims=(
            Claim(
                id="js-candidate-test-c0",
                type=ClaimType.SDK,
                dependency=dependency,
                text=f"uses {dependency}",
            ),
        ),
        meta={"entry_points": ["index.js"]},
    )


def test_js_static_abstains_when_dependency_candidate_is_ambiguous(tmp_path) -> None:
    submission = _submission(tmp_path, "OpenAI + Anthropic")

    verdict = JSStaticBaseline().judge(submission, submission.claims[0])

    assert verdict.verdict is Verdict.INC
    assert "ambiguous claim" in (verdict.rationale or "")


def test_js_static_preserves_single_candidate_cem(tmp_path) -> None:
    submission = _submission(tmp_path, "OpenAI")

    verdict = JSStaticBaseline().judge(submission, submission.claims[0])

    assert verdict.verdict is Verdict.CEM
