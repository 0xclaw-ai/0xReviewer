from __future__ import annotations

import json
from pathlib import Path

import pytest

from benchmark.native_metric_package import dependency_recall, score_deveval


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )


def test_dependency_recall_matches_official_set_formula() -> None:
    reference = {
        "intra_class": ["a"],
        "intra_file": ["b"],
        "cross_file": ["c"],
    }
    generated = {
        "intra_class": ["a", "extra"],
        "intra_file": [],
        "cross_file": ["c"],
    }
    assert dependency_recall(generated, reference) == pytest.approx(2 / 3)
    assert dependency_recall(None, reference) == 0.0


def test_dependency_recall_rejects_standalone_rows() -> None:
    with pytest.raises(ValueError, match="standalone"):
        dependency_recall(
            {"intra_class": [], "intra_file": [], "cross_file": []},
            {"intra_class": [], "intra_file": [], "cross_file": []},
        )


def test_score_deveval_applies_official_max_at_k_and_exclusion(
    tmp_path: Path,
) -> None:
    completion = tmp_path / "completion.jsonl"
    log = tmp_path / "log.jsonl"
    data = tmp_path / "data.jsonl"
    outputs = [
        {"namespace": "kept", "completion": "a"},
        {"namespace": "kept", "completion": "b"},
        {"namespace": "excluded", "completion": "x"},
        {"namespace": "excluded", "completion": "y"},
    ]
    _write_jsonl(completion, outputs)
    _write_jsonl(
        data,
        [
            {
                "namespace": "kept",
                "dependency": {
                    "intra_class": ["dep"],
                    "intra_file": [],
                    "cross_file": [],
                },
            },
            {
                "namespace": "excluded",
                "dependency": {
                    "intra_class": [],
                    "intra_file": [],
                    "cross_file": [],
                },
            },
        ],
    )
    _write_jsonl(
        log,
        [
            {
                "namespace": "kept",
                "completion": "a",
                "generated_dependency": None,
            },
            {
                "namespace": "kept",
                "completion": "b",
                "generated_dependency": {
                    "intra_class": ["dep"],
                    "intra_file": [],
                    "cross_file": [],
                },
            },
        ],
    )

    result = score_deveval(
        completion_path=completion,
        log_path=log,
        data_path=data,
        ks=(1, 2),
    )
    assert result["official_scored_namespaces"] == 1
    assert result["official_excluded_namespaces"] == 1
    assert result["recall_at_k"] == {"1": 0.0, "2": 1.0}
