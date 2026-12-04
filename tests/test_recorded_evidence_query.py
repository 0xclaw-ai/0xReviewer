"""Tests for label-free evidence-query plan replay."""

from __future__ import annotations

from importlib import import_module
import json
from pathlib import Path

import pytest

_recorded_evidence_query = import_module("0xreviewer.claims.recorded_evidence_query")
_schema = import_module("0xreviewer.schema")

RecordedEvidenceQueryPlanner = _recorded_evidence_query.RecordedEvidenceQueryPlanner
Claim = _schema.Claim
ClaimType = _schema.ClaimType
Submission = _schema.Submission


def _prediction(submission_id: str, *, alias: str = "PromptAPI") -> dict[str, object]:
    hashes = {
        "prompt": "a" * 64,
        "response": "b" * 64,
    }
    detail = (
        "planner=deepseek:test; "
        f"prompt_sha256={hashes['prompt']}; response_sha256={hashes['response']}; "
        "refinement_prompt_sha256=None; refinement_response_sha256=None; "
        'dynamic_merge={"available": false}; '
        + json.dumps(
            {
                "atoms": [
                    {
                        "name": "Prompt API",
                        "aliases": [alias],
                        "best_alias": alias,
                        "level": "path_invoked",
                        "pointer": "src/main.ts:10",
                    }
                ],
                "contribution_defects": [],
            },
            sort_keys=True,
        )
    )
    return {
        "submission_id": submission_id,
        "verdict": "sup",
        "evidence": [{"kind": "static", "pointer": "evidence_query_receipt", "detail": detail}],
    }


def _submission(submission_id: str) -> Submission:
    return Submission(
        id=submission_id,
        pitch="pitch",
        readme="readme",
        claims=(
            Claim(
                id=f"{submission_id}-c0",
                type=ClaimType.SDK,
                dependency="Prompt API",
                text="Prompt API",
            ),
        ),
    )


def test_replay_keeps_only_atom_names_and_aliases(tmp_path: Path) -> None:
    source = tmp_path / "predictions.jsonl"
    source.write_text(
        json.dumps(_prediction("real-labeled-001")) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    planner = RecordedEvidenceQueryPlanner.from_prediction_paths([source])
    submission = _submission("real-labeled-001")
    receipt = planner.plan(submission, submission.claims[0])

    assert receipt.planner_id == "recorded-query-plan:offline"
    assert receipt.atoms[0].name == "Prompt API"
    assert receipt.atoms[0].aliases == ("PromptAPI",)
    serialized = receipt.model_dump_json()
    assert "path_invoked" not in serialized
    assert "src/main.ts:10" not in serialized
    assert "verdict" not in serialized


def test_conflicting_replay_plans_fail_closed(tmp_path: Path) -> None:
    first = tmp_path / "first.jsonl"
    second = tmp_path / "second.jsonl"
    first.write_text(
        json.dumps(_prediction("real-labeled-001", alias="PromptAPI")) + "\n",
        encoding="utf-8",
    )
    second.write_text(
        json.dumps(_prediction("real-labeled-001", alias="window.ai")) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="conflicting recorded query plans"):
        RecordedEvidenceQueryPlanner.from_prediction_paths([first, second])


def test_replay_backend_cannot_call_external_model(tmp_path: Path) -> None:
    source = tmp_path / "predictions.jsonl"
    source.write_text(
        json.dumps(_prediction("real-labeled-001")) + "\n",
        encoding="utf-8",
    )
    planner = RecordedEvidenceQueryPlanner.from_prediction_paths([source])

    with pytest.raises(RuntimeError, match="must not call"):
        planner.backend.complete("do not send")
