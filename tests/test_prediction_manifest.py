"""Tests for physically label-free prediction inputs."""

from __future__ import annotations

from importlib import import_module
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

_prediction_manifest = import_module("0xreviewer.bench.prediction_manifest")
_final_prediction_manifest = import_module("0xreviewer.harness.final_prediction_manifest")
_schema = import_module("0xreviewer.schema")

PredictionRecord = _prediction_manifest.PredictionRecord
load_prediction_manifest = _prediction_manifest.load_prediction_manifest
prepare_dev_canary_manifest = _final_prediction_manifest.prepare_dev_canary_manifest
prepare_manifest = _final_prediction_manifest.prepare_manifest
verify_manifest = _final_prediction_manifest.verify_manifest
Claim = _schema.Claim
ClaimType = _schema.ClaimType


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/frozen/final-eval-v2/final_186.md"
requires_source = pytest.mark.skipif(
    not SOURCE.exists(),
    reason="the annotated 186-project source list is not part of the public release",
)


def _record() -> PredictionRecord:
    return PredictionRecord(
        id="real-labeled-001",
        source="Devpost",
        project="Example",
        event="Example Event",
        award_status="Finalist",
        project_url="https://example.invalid/project",
        repo_url="https://github.com/example/project",
        dependency_clues="Prompt API",
        claim=Claim(
            id="real-labeled-001-c0",
            type=ClaimType.SDK,
            dependency="Prompt API",
            text="Prompt API",
        ),
    )


@pytest.mark.parametrize(
    "forbidden",
    ("raw_cem", "evidence_text", "label", "human_verdict", "annotator_id"),
)
def test_prediction_record_rejects_annotation_fields(forbidden: str) -> None:
    value = _record().model_dump(mode="json")
    value[forbidden] = "must not enter inference"

    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        PredictionRecord.model_validate(value)


def test_prediction_manifest_rejects_duplicate_ids(tmp_path: Path) -> None:
    path = tmp_path / "prediction.jsonl"
    row = _record().model_dump(mode="json")
    path.write_text(
        json.dumps(row) + "\n" + json.dumps(row) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    with pytest.raises(ValueError, match="duplicate prediction submission ID"):
        load_prediction_manifest(path)


@requires_source
def test_prepare_final_manifest_physically_removes_annotation_fields(tmp_path: Path) -> None:
    out = tmp_path / "prediction_records.jsonl"
    receipt = prepare_manifest(
        source_path=ROOT / "data/frozen/final-eval-v2/final_186.md",
        assignments_path=ROOT / "data/frozen/final-eval-v2/cohort_assignments.jsonl",
        out_path=out,
    )

    assert receipt["row_count"] == 151
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 151
    forbidden = {
        "raw_cem",
        "evidence_text",
        "label",
        "human_verdict",
        "annotator_id",
        "notes",
    }
    assert all(not (forbidden & set(row)) for row in rows)
    assert (
        verify_manifest(
            manifest_path=out,
            receipt_path=out.with_suffix(out.suffix + ".receipt.json"),
        )["receipt_sha256"]
        == receipt["receipt_sha256"]
    )


@requires_source
def test_prepare_dev_canary_requires_frozen_excluded_submission(tmp_path: Path) -> None:
    out = tmp_path / "dev_canary.jsonl"
    receipt = prepare_dev_canary_manifest(
        source_path=ROOT / "data/frozen/final-eval-v2/final_186.md",
        assignments_path=ROOT / "data/frozen/final-eval-v2/cohort_assignments.jsonl",
        submission_id="real-labeled-001",
        out_path=out,
    )

    assert receipt["cohort"] == "excluded"
    assert receipt["row_count"] == 1
    assert load_prediction_manifest(out)[0].id == "real-labeled-001"
    with pytest.raises(ValueError, match="frozen excluded submission"):
        prepare_dev_canary_manifest(
            source_path=ROOT / "data/frozen/final-eval-v2/final_186.md",
            assignments_path=ROOT / "data/frozen/final-eval-v2/cohort_assignments.jsonl",
            submission_id="real-labeled-002",
            out_path=tmp_path / "not_dev.jsonl",
        )
