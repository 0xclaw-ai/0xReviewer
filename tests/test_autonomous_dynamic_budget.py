from __future__ import annotations

from importlib import import_module
import os
from pathlib import Path
import time

import pytest

_autonomous_dynamic = import_module("0xreviewer.baselines.autonomous_dynamic")

AutonomousDynamicReview = import_module("0xreviewer.agentic.dynamic_models").AutonomousDynamicReview
_review_in_killable_process = _autonomous_dynamic._review_in_killable_process


class _ImmediateVerifier:
    def review(self, record, materializations, **kwargs):
        del materializations, kwargs
        return AutonomousDynamicReview(
            submission_id=record.id,
            status="agent_failed",
            model_id="test-model",
            budget_s=5,
            duration_s=0.0,
            diagnostics=("test",),
        )


class _HangingVerifier:
    def review(self, record, materializations, **kwargs):
        del record, materializations, kwargs
        time.sleep(30)
        raise AssertionError("unreachable")


class _Record:
    id = "project-1"


@pytest.mark.skipif(os.name != "nt", reason="Windows process-budget fallback")
def test_windows_dynamic_worker_returns_without_queue_join(tmp_path: Path) -> None:
    review = _review_in_killable_process(
        _ImmediateVerifier(),
        _Record(),
        (),
        repo_pins_path=tmp_path / "pins.jsonl",
        model_id="test-model",
        model_base_url=None,
        budget_s=5,
        event_path=tmp_path / "events.jsonl",
    )
    assert review.status == "agent_failed"


@pytest.mark.skipif(os.name != "nt", reason="Windows process-budget fallback")
def test_windows_dynamic_worker_enforces_wall_clock_budget(tmp_path: Path) -> None:
    started = time.monotonic()
    with pytest.raises(TimeoutError, match="hard project budget exhausted"):
        _review_in_killable_process(
            _HangingVerifier(),
            _Record(),
            (),
            repo_pins_path=tmp_path / "pins.jsonl",
            model_id="test-model",
            model_base_url=None,
            budget_s=1,
            event_path=tmp_path / "events.jsonl",
        )
    assert time.monotonic() - started < 10
