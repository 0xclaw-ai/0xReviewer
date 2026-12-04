from __future__ import annotations

from importlib import import_module
import math

import pytest

_credible_metrics = import_module("0xreviewer.harness.credible_metrics")
_final_provisional_evaluation = import_module("0xreviewer.harness.final_provisional_evaluation")
_schema = import_module("0xreviewer.schema")

ScoredPrediction = _credible_metrics.ScoredPrediction
exact_mcnemar = _credible_metrics.exact_mcnemar
project_cluster_bootstrap = _credible_metrics.project_cluster_bootstrap
score_predictions = _credible_metrics.score_predictions
wilson_interval = _credible_metrics.wilson_interval
_pairwise_mcnemar = _final_provisional_evaluation._pairwise_mcnemar
ClaimLabel = import_module("0xreviewer.rubric").ClaimLabel
ResultRow = _schema.ResultRow
Verdict = _schema.Verdict


def _row(project: str, gold: str, predicted: str, claim: str | None = None):
    return ScoredPrediction(
        submission_id=project,
        claim_id=claim,
        gold_verdict=gold,
        predicted_verdict=predicted,
    )


def test_wilson_interval_is_bounded_for_small_samples() -> None:
    interval = wilson_interval(0, 1)

    assert interval.low == 0.0
    assert 0.79 < interval.high < 0.80
    with pytest.raises(ValueError):
        wilson_interval(1, 0)


def test_pairwise_mcnemar_can_score_one_frozen_cohort() -> None:
    labels = {
        claim_id: ClaimLabel(submission_id=claim_id, claim_id=claim_id, verdict=verdict)
        for claim_id, verdict in (("c1", Verdict.SUP), ("c2", Verdict.INC), ("c3", Verdict.SUP))
    }

    def row(method: str, claim_id: str, verdict: Verdict) -> ResultRow:
        return ResultRow(
            submission_id=claim_id,
            claim_id=claim_id,
            judge_id=method,
            backbone_id="offline:test",
            prompt_hash="none",
            verdict=verdict,
        )

    result = _pairwise_mcnemar(
        {
            "left": [row("left", "c1", Verdict.SUP), row("left", "c2", Verdict.SUP)],
            "right": [row("right", "c1", Verdict.INC), row("right", "c2", Verdict.INC)],
        },
        labels,
    )[0]

    assert result["first_only_correct"] == 1
    assert result["second_only_correct"] == 1
    assert result["discordant"] == 2


def test_score_reports_abstention_coverage_and_unconditional_errors() -> None:
    rows = (
        _row("p1", "cem", "cem"),
        _row("p2", "cem", "inc"),
        _row("p3", "sup", "sup"),
        _row("p4", "sup", "cem"),
        _row("p5", "sup", "out_of_scope"),
    )

    report = score_predictions(rows)

    assert report.coverage.value == pytest.approx(3 / 5)
    assert report.abstention_rate.value == pytest.approx(2 / 5)
    assert report.unconditional_accuracy.value == pytest.approx(2 / 5)
    assert report.selective_accuracy.value == pytest.approx(2 / 3)
    assert report.cem_precision.value == pytest.approx(1 / 2)
    assert report.cem_recall.value == pytest.approx(1 / 2)
    assert report.false_cem_rate.value == pytest.approx(1 / 3)
    assert report.cem_f1 == pytest.approx(1 / 2)


def test_project_cluster_bootstrap_is_seeded_and_keeps_claim_clusters() -> None:
    rows = (
        _row("p1", "cem", "cem", "c1"),
        _row("p1", "cem", "inc", "c2"),
        _row("p2", "sup", "sup", "c1"),
        _row("p3", "sup", "inc", "c1"),
    )

    first = project_cluster_bootstrap(rows, "coverage", iterations=200, seed=7)
    second = project_cluster_bootstrap(rows, "coverage", iterations=200, seed=7)

    assert first == second
    assert first.point_estimate == pytest.approx(1 / 2)
    assert first.resampling_unit == "project"


def test_exact_mcnemar_uses_paired_project_correctness() -> None:
    first = tuple(_row(f"p{index}", "sup", "sup") for index in range(4))
    second = (
        _row("p0", "sup", "cem"),
        _row("p1", "sup", "cem"),
        _row("p2", "sup", "cem"),
        _row("p3", "sup", "sup"),
    )

    result = exact_mcnemar(first, second)

    assert result.first_only_correct == 3
    assert result.second_only_correct == 0
    assert result.discordant_pairs == 3
    assert math.isclose(result.p_value_two_sided, 0.25)


def test_exact_mcnemar_rejects_claim_level_pseudoreplication() -> None:
    claim_row = (_row("p1", "cem", "cem", "claim-1"),)

    with pytest.raises(ValueError, match="project-level"):
        exact_mcnemar(claim_row, claim_row)
