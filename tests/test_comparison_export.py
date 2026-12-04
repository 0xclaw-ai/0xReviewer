from __future__ import annotations

import pytest

from importlib import import_module

_comparison_export = import_module("0xreviewer.harness.comparison_export")
_schema = import_module("0xreviewer.schema")

_exact_mcnemar_p = _comparison_export._exact_mcnemar_p
_multiclass_metrics = _comparison_export._multiclass_metrics
_pairwise_exact = _comparison_export._pairwise_exact
_wilson_interval = _comparison_export._wilson_interval
ResultRow = _schema.ResultRow
Verdict = _schema.Verdict


def _row(claim_id: str, verdict: Verdict) -> ResultRow:
    return ResultRow(
        submission_id=claim_id,
        claim_id=claim_id,
        judge_id="test",
        backbone_id="test",
        prompt_hash="test",
        verdict=verdict,
    )


def test_multiclass_metrics_expose_majority_class_reference() -> None:
    labels = {"a": "sup", "b": "sup", "c": "part", "d": "cem"}
    rows = [_row(claim_id, Verdict.SUP) for claim_id in labels]

    metrics = _multiclass_metrics(rows, labels)

    assert metrics["balanced_accuracy"] == pytest.approx(1 / 3)
    assert metrics["macro_f1"] == pytest.approx((2 * 0.5 * 1.0 / 1.5) / 3)


def test_wilson_interval_does_not_overstate_four_of_four() -> None:
    low, high = _wilson_interval(4, 4)

    assert low == pytest.approx(0.5101, abs=0.0001)
    assert high == pytest.approx(1.0)


def test_pairwise_exact_reports_paired_wins_and_losses() -> None:
    pairwise = _pairwise_exact(
        {
            "a": {"c1": True, "c2": True, "c3": False, "c4": False},
            "b": {"c1": True, "c2": False, "c3": True, "c4": False},
        }
    )

    assert pairwise == [
        {
            "method_a": "a",
            "method_b": "b",
            "a_only_correct": 1,
            "b_only_correct": 1,
            "both_correct": 1,
            "neither_correct": 1,
            "accuracy_difference_a_minus_b": 0.0,
            "exact_mcnemar_p": 1.0,
        }
    ]
    assert _exact_mcnemar_p(5, 0) == pytest.approx(0.0625)
