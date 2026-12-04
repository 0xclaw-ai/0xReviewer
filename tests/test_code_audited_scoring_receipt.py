import hashlib
from importlib import import_module
import json
from pathlib import Path

import pytest

_code_audited_scoring_receipt = import_module("0xreviewer.harness.code_audited_scoring_receipt")

_canonical_sha256 = _code_audited_scoring_receipt._canonical_sha256
seal_scoring_results = _code_audited_scoring_receipt.seal_scoring_results


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8", newline="\n")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_scoring_receipt_binds_audited_labels_predictions_and_scores(tmp_path: Path) -> None:
    labels = tmp_path / "labels.md"
    labels.write_text("human labels\n", encoding="utf-8", newline="\n")
    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text('{"id":1}\n', encoding="utf-8", newline="\n")
    audit = {
        "passed": True,
        "issues": [],
        "labels_sha256": _sha(labels),
        "evidence_ledger_sha256": _sha(ledger),
    }
    audit["receipt_sha256"] = _canonical_sha256(audit, "receipt_sha256")
    audit_path = tmp_path / "audit.json"
    _write_json(audit_path, audit)

    prediction_file = tmp_path / "predictions" / "method__accuracy.jsonl"
    prediction_file.parent.mkdir()
    prediction_file.write_text('{"id":1}\n', encoding="utf-8", newline="\n")
    prediction = {
        "prediction_manifest_sha256": "manifest",
        "methods": [
            {
                "method_id": "method",
                "cohort": "accuracy",
                "path": "predictions/method__accuracy.jsonl",
                "row_count": 1,
                "sha256": _sha(prediction_file),
            }
        ],
    }
    prediction["receipt_sha256"] = _canonical_sha256(prediction, "receipt_sha256")
    prediction_path = tmp_path / "prediction_receipt.json"
    _write_json(prediction_path, prediction)

    scores = tmp_path / "scores"
    comparison = {
        "labels_sha256": _sha(labels),
        "metrics": {"method": {"all": {"exact_accuracy": 1.0}}},
        "formal_blockers": ["single human"],
    }
    comparison["result_sha256"] = _canonical_sha256(comparison, "result_sha256")
    _write_json(scores / "comparison.json", comparison)
    dataset = tmp_path / "dataset.md"
    dataset.write_text("dataset\n", encoding="utf-8")
    assignments = tmp_path / "assignments.jsonl"
    assignments.write_text("{}\n", encoding="utf-8")
    scorer = tmp_path / "scorer.py"
    scorer.write_text("pass\n", encoding="utf-8")
    audit_source = tmp_path / "audit.py"
    audit_source.write_text("pass\n", encoding="utf-8")

    receipt = seal_scoring_results(
        audit_receipt_path=audit_path,
        labels_path=labels,
        evidence_ledger_path=ledger,
        prediction_receipt_path=prediction_path,
        run_root=tmp_path,
        dataset_path=dataset,
        assignments_path=assignments,
        scores_dir=scores,
        scorer_source_path=scorer,
        audit_source_path=audit_source,
        out_path=scores / "scoring_receipt.json",
    )

    assert receipt["ground_truth_labels_sha256"] == _sha(labels)
    assert receipt["prediction_files"][0]["sha256"] == _sha(prediction_file)
    assert receipt["comparison_result_sha256"] == comparison["result_sha256"]
    assert receipt["prediction_rerun_during_scoring"] is False


def test_scoring_receipt_rejects_a_failed_ground_truth_gate(tmp_path: Path) -> None:
    audit = {"passed": False, "issues": [{"message": "bad pointer"}]}
    audit["receipt_sha256"] = _canonical_sha256(audit, "receipt_sha256")
    audit_path = tmp_path / "audit.json"
    _write_json(audit_path, audit)

    with pytest.raises(ValueError, match="did not pass"):
        seal_scoring_results(
            audit_receipt_path=audit_path,
            labels_path=tmp_path / "missing-labels",
            evidence_ledger_path=tmp_path / "missing-ledger",
            prediction_receipt_path=tmp_path / "missing-prediction",
            run_root=tmp_path,
            dataset_path=tmp_path / "missing-dataset",
            assignments_path=tmp_path / "missing-assignments",
            scores_dir=tmp_path / "scores",
            scorer_source_path=tmp_path / "missing-scorer",
            audit_source_path=tmp_path / "missing-audit",
            out_path=tmp_path / "receipt.json",
        )
