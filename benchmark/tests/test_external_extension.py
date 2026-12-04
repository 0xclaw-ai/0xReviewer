from __future__ import annotations

import pytest

from benchmark.common import read_json
from benchmark.external_run import (
    ADDENDUM_ID,
    EXPECTED_CALLS,
    EXTERNAL_METHODS,
    MultiRecordingBackend,
)
from importlib import import_module

FakeBackend = import_module("0xreviewer.harness.backends").FakeBackend


def test_addendum_freezes_existing_external_workflows() -> None:
    addendum = read_json("benchmark/external_baseline_addendum.json")
    assert addendum["addendum_id"] == ADDENDUM_ID
    assert addendum["disclosure"]["type"] == "post_hoc_baseline_extension"
    assert addendum["disclosure"]["gold_status"].startswith("v1 gold was already revealed")
    assert set(addendum["methods"]) == set(EXTERNAL_METHODS)
    assert {
        method: addendum["methods"][method]["calls_per_case"]
        for method in EXTERNAL_METHODS
    } == EXPECTED_CALLS


def test_multi_recording_backend_keeps_all_stages_in_one_case() -> None:
    backend = MultiRecordingBackend(FakeBackend(lambda prompt: prompt.upper()))
    backend.begin_case()
    assert backend.complete("first") == "FIRST"
    assert backend.complete("second") == "SECOND"
    receipts = backend.pop_receipts()
    assert len(receipts) == 2
    assert all(receipt.response_sha256 for receipt in receipts)
    assert backend.pop_receipts() == ()


def test_multi_recording_backend_preserves_stage_failure() -> None:
    def fail(_prompt: str) -> str:
        raise TimeoutError("fixture")

    backend = MultiRecordingBackend(FakeBackend(fail))
    backend.begin_case()
    with pytest.raises(TimeoutError):
        backend.complete("stage")
    receipts = backend.pop_receipts()
    assert len(receipts) == 1
    assert receipts[0].error_type == "TimeoutError"
    assert receipts[0].response_sha256 is None
