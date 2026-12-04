"""Replay label-free query plans while recomputing all repository evidence."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from typing import Any, Sequence

from .evidence_query import EvidenceQueryAtom, EvidenceQueryReceipt
from ..schema import Claim, Submission


_DETAIL_MARKER = '; {"atoms":'


class RecordedPlannerBackend:
    """Backend identity for an offline plan replay; completion is intentionally disabled."""

    id = "recorded-query-plan:offline"

    def complete(self, prompt: str, *, system: str | None = None) -> str:
        del prompt, system
        raise RuntimeError("recorded query-plan replay must not call an external model")


class RecordedEvidenceQueryPlanner:
    """Return recorded atom/alias proposals without reusing any prior verdict or code fact."""

    def __init__(
        self,
        receipts: dict[str, EvidenceQueryReceipt],
        *,
        source_hashes: dict[str, str],
    ) -> None:
        self._receipts = dict(receipts)
        self.source_hashes = dict(sorted(source_hashes.items()))
        self.backend = RecordedPlannerBackend()

    @classmethod
    def from_prediction_paths(cls, paths: Sequence[str | Path]) -> "RecordedEvidenceQueryPlanner":
        receipts: dict[str, EvidenceQueryReceipt] = {}
        source_hashes: dict[str, str] = {}
        for raw_path in paths:
            path = Path(raw_path)
            source_hashes[str(path.resolve())] = _sha256(path)
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                submission_id = str(row["submission_id"])
                receipt = _receipt_from_prediction_row(row)
                if receipt is None:
                    continue
                previous = receipts.get(submission_id)
                if previous is not None and previous.atoms != receipt.atoms:
                    raise ValueError(f"conflicting recorded query plans for {submission_id}")
                receipts[submission_id] = receipt
        return cls(receipts, source_hashes=source_hashes)

    def plan(self, submission: Submission, claim: Claim) -> EvidenceQueryReceipt:
        del claim
        receipt = self._receipts.get(submission.id)
        if receipt is not None:
            return receipt
        missing = hashlib.sha256(f"missing:{submission.id}".encode("utf-8")).hexdigest()
        return EvidenceQueryReceipt(
            planner_id=self.backend.id,
            prompt_sha256=missing,
            response_sha256=missing,
            diagnostics=("recorded query plan unavailable",),
        )

    @property
    def submission_ids(self) -> frozenset[str]:
        return frozenset(self._receipts)


def _receipt_from_prediction_row(row: dict[str, Any]) -> EvidenceQueryReceipt | None:
    for evidence in row.get("evidence", []):
        if evidence.get("pointer") != "evidence_query_receipt":
            continue
        detail = str(evidence.get("detail", ""))
        marker = detail.find(_DETAIL_MARKER)
        if marker < 0:
            continue
        diagnostic = json.loads(detail[marker + 2 :])
        atoms = tuple(
            EvidenceQueryAtom(
                name=str(item["name"]),
                aliases=tuple(str(alias) for alias in item.get("aliases", [])),
            )
            for item in diagnostic.get("atoms", [])
            if item.get("name") and item.get("aliases")
        )
        return EvidenceQueryReceipt(
            planner_id="recorded-query-plan:offline",
            prompt_sha256=_required_hash(detail, "prompt_sha256"),
            response_sha256=_required_hash(detail, "response_sha256"),
            refinement_prompt_sha256=_optional_hash(detail, "refinement_prompt_sha256"),
            refinement_response_sha256=_optional_hash(detail, "refinement_response_sha256"),
            atoms=atoms,
            diagnostics=("replayed label-free atom/alias plan; evidence recomputed",),
        )
    return None


def _required_hash(detail: str, field: str) -> str:
    value = _metadata_value(detail, field)
    if value is None or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError(f"recorded query plan has invalid {field}")
    return value


def _optional_hash(detail: str, field: str) -> str | None:
    value = _metadata_value(detail, field)
    if value in {None, "None"}:
        return None
    if not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError(f"recorded query plan has invalid {field}")
    return value


def _metadata_value(detail: str, field: str) -> str | None:
    match = re.search(rf"(?:^|; ){re.escape(field)}=([^;]+)", detail)
    return match.group(1).strip() if match is not None else None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
