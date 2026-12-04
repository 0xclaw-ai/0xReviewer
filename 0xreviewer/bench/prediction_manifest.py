"""Strict label-free records for prediction-only processes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

from pydantic import BaseModel, ConfigDict

from ..schema import Claim


class PredictionRecord(BaseModel):
    """One frozen prediction input with no annotation or prior-system fields."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = "label-free-prediction-record-v1"
    id: str
    source: str
    project: str
    event: str
    award_status: str
    project_url: str
    repo_url: str
    dependency_clues: str
    claim: Claim


def load_prediction_manifest(path: str | Path) -> list[PredictionRecord]:
    records: list[PredictionRecord] = []
    seen_ids: set[str] = set()
    seen_claims: set[str] = set()
    for line_number, line in enumerate(
        Path(path).read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        value = json.loads(line)
        record = PredictionRecord.model_validate(value)
        if record.id in seen_ids:
            raise ValueError(
                f"duplicate prediction submission ID on line {line_number}: {record.id}"
            )
        if record.claim.id in seen_claims:
            raise ValueError(
                f"duplicate prediction claim ID on line {line_number}: {record.claim.id}"
            )
        seen_ids.add(record.id)
        seen_claims.add(record.claim.id)
        records.append(record)
    if not records:
        raise ValueError("prediction manifest is empty")
    return records


def write_prediction_manifest(path: str | Path, records: Sequence[PredictionRecord]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        "".join(record.model_dump_json() + "\n" for record in records),
        encoding="utf-8",
        newline="\n",
    )
