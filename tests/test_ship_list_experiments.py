from __future__ import annotations

from fractions import Fraction
from pathlib import Path

from benchmark.checker_score import _metrics as checker_metrics
from benchmark.reviewer_score import _attach_external_exact_intervals
from benchmark.ship_list_experiments import (
    _descending_ranks,
    _run_atomic_with_quorum,
)


def test_external_interval_attachment_preserves_point_estimate() -> None:
    gold = {"a": "sup", "b": "cem", "c": "sup", "d": "cem"}
    prediction = {"a": "sup", "b": "cem", "c": "inc", "d": "cem"}
    clusters = {"a": "one", "b": "one", "c": "two", "d": "two"}
    report = checker_metrics(gold, prediction)

    _attach_external_exact_intervals(
        report,
        gold=gold,
        prediction=prediction,
        clusters=clusters,
    )

    assert report["exact_accuracy"] == 0.75
    assert report["cluster_count"] == 2
    assert report["exact_wilson95_low"] < 0.75 < report["exact_wilson95_high"]
    assert (
        report["exact_cluster_bootstrap95_low"]
        <= 0.75
        <= report["exact_cluster_bootstrap95_high"]
    )


def test_quorum_replay_is_flat_for_atomic_direct_invocation(
    tmp_path: Path,
) -> None:
    (tmp_path / "main.py").write_text(
        "def demonstrate():\n"
        "    return codec.encode('value')\n",
        encoding="utf-8",
    )
    value = _external_value(tmp_path, dependency="codec")

    verdicts = {
        _run_atomic_with_quorum(value, quorum)["verdict"]
        for quorum in (Fraction(1, 2), Fraction(2, 3), Fraction(1, 1))
    }

    assert verdicts == {"sup"}


def test_complete_atomic_absence_stays_cem_across_positive_quorums(
    tmp_path: Path,
) -> None:
    (tmp_path / "main.py").write_text(
        "def demonstrate():\n"
        "    return 'local value'\n",
        encoding="utf-8",
    )
    value = _external_value(tmp_path, dependency="codec")

    verdicts = {
        _run_atomic_with_quorum(value, quorum)["verdict"]
        for quorum in (Fraction(1, 2), Fraction(2, 3), Fraction(1, 1))
    }

    assert verdicts == {"cem"}


def test_descending_ranks_keep_ties() -> None:
    assert _descending_ranks({"a": 0.9, "b": 0.8, "c": 0.8, "d": 0.1}) == {
        "a": 1,
        "b": 2,
        "c": 2,
        "d": 4,
    }


def _external_value(repo: Path, *, dependency: str) -> dict[str, object]:
    claim = {
        "id": "case-c0",
        "type": "sdk",
        "text": f"The candidate invokes {dependency}.",
        "dependency": dependency,
        "demo_anchor": "demonstrate",
    }
    return {
        "case_id": "case",
        "claim": claim,
        "submission": {
            "id": "case",
            "pitch": "demo",
            "readme": "demo",
            "repo_path": str(repo),
            "claims": [claim],
            "meta": {"entry_points": ["main.py"]},
        },
        "protected_source": False,
    }
