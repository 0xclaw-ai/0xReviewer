from __future__ import annotations

import json
from pathlib import Path

import pytest

from benchmark.score import _unique_by_case


def test_duplicate_case_ids_fail_closed() -> None:
    rows = [{"case_id": "x", "value": 1}, {"case_id": "x", "value": 1}]
    with pytest.raises(ValueError, match="duplicate"):
        _unique_by_case(rows, "fixture")


def test_public_input_manifest_contains_no_raw_gold_fields() -> None:
    path = (
        Path(__file__).parents[1]
        / "results"
        / "external-cem-3bench-v1"
        / "input_manifest.jsonl"
    )
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 144
    for row in rows:
        assert not {"label", "gold", "verdict"} & set(row)
