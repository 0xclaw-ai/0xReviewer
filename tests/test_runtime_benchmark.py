from __future__ import annotations

import json

import pytest

from benchmark.common import canonical_sha256
from benchmark.runtime_benchmark import (
    _write_csv,
    _write_markdown,
    semantic_prediction_sha256,
    summarize,
)


def test_semantic_prediction_hash_ignores_only_runtime() -> None:
    left = [{"case_id": "a", "verdict": "sup", "runtime_ms": 1.0}]
    right = [{"case_id": "a", "verdict": "sup", "runtime_ms": 99.0}]
    changed = [{"case_id": "a", "verdict": "cem", "runtime_ms": 1.0}]

    assert semantic_prediction_sha256(left) == semantic_prediction_sha256(right)
    assert semantic_prediction_sha256(left) != semantic_prediction_sha256(changed)


def test_summarize_uses_median_and_nearest_rank_p95() -> None:
    result = summarize([1.0, 2.0, 3.0, 4.0])

    assert result["mean"] == pytest.approx(2.5)
    assert result["median"] == pytest.approx(2.5)
    assert result["stdev"] == pytest.approx(1.2909944487)
    assert result["min"] == 1.0
    assert result["max"] == 4.0
    assert result["p95_nearest_rank"] == 4.0


def test_report_writers_emit_paper_runtime_table(tmp_path) -> None:
    summary = {
        field: summarize(values)
        for field, values in {
            "process_wall_ms": [1000.0, 2000.0],
            "pipeline_wall_ms": [800.0, 1200.0],
            "input_validation_ms": [100.0, 200.0],
            "prediction_loop_ms": [600.0, 1000.0],
            "serialization_ms": [100.0, 100.0],
            "per_case_core_ms_total": [500.0, 900.0],
        }.items()
    }
    manifest = {
        "protocol": {
            "measured_fresh_process_trials": 2,
            "warmups_excluded": 1,
        },
        "summary_ms": summary,
    }
    csv_path = tmp_path / "COMPARISON.csv"
    md_path = tmp_path / "COMPARISON.md"

    _write_csv(csv_path, manifest)
    _write_markdown(md_path, manifest)

    csv = csv_path.read_text(encoding="utf-8")
    markdown = md_path.read_text(encoding="utf-8")
    assert "process_wall_median_s" in csv
    assert "1.500000" in csv
    assert "| 0xReviewer v4 | 144 | 2 | 1.500 |" in markdown
    assert "Gold and existing prediction rows are not loaded" in markdown


def test_manifest_self_hash_convention() -> None:
    manifest = {"schema_version": "test", "value": 1}
    manifest["manifest_sha256"] = canonical_sha256(manifest)
    expected = manifest.pop("manifest_sha256")
    assert canonical_sha256(manifest) == expected
    assert json.loads(json.dumps(manifest)) == manifest
