"""Regression tests for content-addressed Final-151 checkpoints."""

from __future__ import annotations

from importlib import import_module
import json
from pathlib import Path

import pytest

_final_provisional_evaluation = import_module("0xreviewer.harness.final_provisional_evaluation")

CHECKPOINT_SCHEMA_VERSION = _final_provisional_evaluation.CHECKPOINT_SCHEMA_VERSION
_checkpoint_fingerprint = _final_provisional_evaluation._checkpoint_fingerprint
_checkpoint_rows = _final_provisional_evaluation._checkpoint_rows


def _row(submission_id: str = "real-labeled-001") -> dict[str, str]:
    return {"submission_id": submission_id, "verdict": "SUP"}


def test_checkpoint_loader_rejects_legacy_and_wrong_fingerprint(tmp_path: Path) -> None:
    checkpoint = tmp_path / "rows.jsonl"
    checkpoint.write_text(
        "".join(
            (
                json.dumps(_row("legacy")) + "\n",
                json.dumps(
                    {
                        "schema_version": CHECKPOINT_SCHEMA_VERSION,
                        "fingerprint": "wrong",
                        "row": _row("wrong"),
                    }
                )
                + "\n",
                json.dumps(
                    {
                        "schema_version": CHECKPOINT_SCHEMA_VERSION,
                        "fingerprint": "expected",
                        "row": _row("expected"),
                    }
                )
                + "\n",
            )
        ),
        encoding="utf-8",
        newline="\n",
    )

    assert _checkpoint_rows(checkpoint, expected_fingerprint="expected") == {
        "expected": _row("expected")
    }


def test_checkpoint_fingerprint_changes_when_bound_input_changes(tmp_path: Path) -> None:
    dataset = tmp_path / "dataset.jsonl"
    dataset.write_text("first\n", encoding="utf-8", newline="\n")
    first = _checkpoint_fingerprint(
        kind="test",
        files={"dataset": dataset},
        settings={"method": "eg"},
    )
    dataset.write_text("second\n", encoding="utf-8", newline="\n")
    second = _checkpoint_fingerprint(
        kind="test",
        files={"dataset": dataset},
        settings={"method": "eg"},
    )

    assert first != second


def test_checkpoint_loader_rejects_conflicting_duplicate_submission(tmp_path: Path) -> None:
    checkpoint = tmp_path / "rows.jsonl"
    checkpoint.write_text(
        "".join(
            json.dumps(
                {
                    "schema_version": CHECKPOINT_SCHEMA_VERSION,
                    "fingerprint": "expected",
                    "row": _row("duplicate"),
                }
            )
            + "\n"
            for _ in range(1)
        )
        + json.dumps(
            {
                "schema_version": CHECKPOINT_SCHEMA_VERSION,
                "fingerprint": "expected",
                "row": {"submission_id": "duplicate", "verdict": "CEM"},
            }
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )

    with pytest.raises(ValueError, match="conflicting duplicate checkpoint row"):
        _checkpoint_rows(checkpoint, expected_fingerprint="expected")
