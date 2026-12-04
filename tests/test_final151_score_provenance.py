from __future__ import annotations

import json

import pytest

from benchmark.checker_common import sha256_file
from benchmark.checker_score import _final151_label_provenance


def _audit_for(ledger, *, evidence_ledger_sha256: str | None = None) -> dict[str, object]:
    return {
        "passed": True,
        "formal_gold": True,
        "publication_eligible": True,
        "row_count": 151,
        "evidence_ledger_sha256": evidence_ledger_sha256 or sha256_file(ledger),
        "scoring_reference_status": "two_human_third_human_adjudicated_code_audited",
        "receipt_sha256": "audit-receipt",
        "adjudication_receipt_sha256": "adjudication-receipt",
        "adjudicator_id": "human-third-adjudicator",
    }


def test_final151_label_provenance_accepts_audited_human_adjudication(tmp_path) -> None:
    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text('{"submission_id":"case-1","verdict":"sup"}\n', encoding="utf-8")
    audit = tmp_path / "audit.json"
    audit.write_text(json.dumps(_audit_for(ledger)), encoding="utf-8")

    provenance = _final151_label_provenance(ledger, audit)

    assert provenance["dataset_id"] == "final151_human_adjudicated"
    assert provenance["formal_gold"] is True
    assert provenance["publication_eligible"] is True
    assert provenance["adjudicator_id"] == "human-third-adjudicator"


def test_final151_label_provenance_rejects_unbound_ledger(tmp_path) -> None:
    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text('{"submission_id":"case-1","verdict":"sup"}\n', encoding="utf-8")
    audit = tmp_path / "audit.json"
    audit.write_text(
        json.dumps(_audit_for(ledger, evidence_ledger_sha256="wrong")),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="does not match"):
        _final151_label_provenance(ledger, audit)
