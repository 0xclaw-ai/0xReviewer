from __future__ import annotations

from importlib import import_module
import json

import pytest

from benchmark.end_to_end_cost import (
    CaseTimingBackend,
    _checker_projection,
    _decision_projection,
    _provider_span,
)
FakeBackend = import_module("0xreviewer.harness.backends").FakeBackend


def test_case_timing_backend_records_success_without_response_content() -> None:
    backend = CaseTimingBackend(FakeBackend(lambda _prompt: "secret response"))
    backend.begin_case()

    assert backend.complete("prompt") == "secret response"
    receipts = backend.pop_case()

    assert len(receipts) == 1
    assert receipts[0]["status"] == "completed"
    assert receipts[0]["elapsed_ms"] >= 0
    assert receipts[0]["prompt_sha256"]
    assert receipts[0]["response_sha256"]
    assert "secret response" not in json.dumps(receipts)


def test_case_timing_backend_records_failure() -> None:
    def fail(_prompt: str) -> str:
        raise RuntimeError("provider down")

    backend = CaseTimingBackend(FakeBackend(fail))
    backend.begin_case()

    with pytest.raises(RuntimeError, match="provider down"):
        backend.complete("prompt")
    receipt = backend.pop_case()[0]
    assert receipt["status"] == "error"
    assert receipt["error_type"] == "RuntimeError"
    assert receipt["response_sha256"] is None


def test_decision_projection_ignores_cost_only_fields() -> None:
    base = {
        "case_id": "case",
        "verdict": "sup",
        "rung": "static",
        "evidence_level": "path_invoked",
        "evidence_pointer": "main.py:1",
        "reason_code": "supported",
        "runtime_ms": 1.0,
    }
    measured = {**base, "runtime_ms": 999.0, "api_runtime_ms": 900.0}
    changed = {**base, "verdict": "cem"}

    assert _decision_projection(base) == _decision_projection(measured)
    assert _decision_projection(base) != _decision_projection(changed)


def test_checker_projection_ignores_fresh_runtime_receipt() -> None:
    base = {
        "case_id": "case",
        "benchmark": "repoexec",
        "cluster_id": "cluster",
        "input_sha256": "a" * 64,
        "method": "scalpel_callgraph",
        "verdict": "sup",
        "reason": "edge",
        "receipt": {"elapsed_seconds": 1.0},
    }
    measured = {
        **base,
        "cost_runtime_ms": 999.0,
        "receipt": {"elapsed_seconds": 4.0},
    }
    changed = {**base, "verdict": "cem"}

    assert _checker_projection(base) == _checker_projection(measured)
    assert _checker_projection(base) != _checker_projection(changed)


def test_provider_span_uses_earliest_start_and_latest_completion() -> None:
    rows = [
        {
            "started_at_utc": "2026-07-25T00:00:02+00:00",
            "completed_at_utc": "2026-07-25T00:00:04+00:00",
        },
        {
            "started_at_utc": "2026-07-25T00:00:00+00:00",
            "completed_at_utc": "2026-07-25T00:00:03+00:00",
        },
    ]

    assert _provider_span(rows) == 4.0
