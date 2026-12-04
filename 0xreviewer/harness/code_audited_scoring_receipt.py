"""Bind code-audited human labels, sealed predictions, and deterministic score artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


SCHEMA_VERSION = "final-151-code-audited-scoring-receipt-v1"


def seal_scoring_results(
    *,
    audit_receipt_path: str | Path,
    labels_path: str | Path,
    evidence_ledger_path: str | Path,
    prediction_receipt_path: str | Path,
    run_root: str | Path,
    dataset_path: str | Path,
    assignments_path: str | Path,
    scores_dir: str | Path,
    scorer_source_path: str | Path,
    audit_source_path: str | Path,
    out_path: str | Path,
) -> dict[str, Any]:
    """Verify every gate and write a receipt for an already completed deterministic score."""

    audit_path = Path(audit_receipt_path)
    labels = Path(labels_path)
    ledger = Path(evidence_ledger_path)
    prediction_path = Path(prediction_receipt_path)
    root = Path(run_root)
    score_root = Path(scores_dir)
    output = Path(out_path)

    audit = _verified_receipt(audit_path, "receipt_sha256")
    if audit.get("passed") is not True or audit.get("issues") != []:
        raise ValueError("ground-truth audit did not pass without issues")
    labels_sha = _sha256(labels)
    if labels_sha != audit.get("labels_sha256"):
        raise ValueError("sealed labels do not match the ground-truth audit")
    ledger_sha = _sha256(ledger)
    if ledger_sha != audit.get("evidence_ledger_sha256"):
        raise ValueError("evidence ledger does not match the ground-truth audit")

    prediction = _verified_receipt(prediction_path, "receipt_sha256")
    prediction_files: list[dict[str, Any]] = []
    for method in prediction.get("methods", []):
        relative = Path(str(method["path"]))
        candidate = root / relative
        actual = _sha256(candidate)
        if actual != method.get("sha256"):
            raise ValueError(f"sealed prediction hash changed: {relative.as_posix()}")
        prediction_files.append(
            {
                "method_id": method["method_id"],
                "cohort": method["cohort"],
                "path": relative.as_posix(),
                "row_count": method["row_count"],
                "sha256": actual,
            }
        )

    comparison_path = score_root / "comparison.json"
    comparison = _verified_receipt(comparison_path, "result_sha256")
    if comparison.get("labels_sha256") != labels_sha:
        raise ValueError("comparison used labels other than the audited sealed copy")
    scored_methods = sorted(comparison.get("metrics", {}))
    predicted_methods = sorted({row["method_id"] for row in prediction_files})
    if scored_methods != predicted_methods:
        raise ValueError("scored methods do not exactly match the sealed prediction receipt")

    output_resolved = output.resolve()
    score_artifacts = []
    for candidate in sorted(path for path in score_root.rglob("*") if path.is_file()):
        if candidate.resolve() == output_resolved:
            continue
        score_artifacts.append(
            {
                "path": candidate.relative_to(score_root).as_posix(),
                "sha256": _sha256(candidate),
            }
        )

    receipt: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "ground_truth_status": "single_human_code_audited_scoring_reference",
        "ground_truth_audit_receipt_sha256": audit["receipt_sha256"],
        "ground_truth_audit_file_sha256": _sha256(audit_path),
        "ground_truth_labels_sha256": labels_sha,
        "ground_truth_evidence_ledger_sha256": ledger_sha,
        "prediction_receipt_sha256": prediction["receipt_sha256"],
        "prediction_receipt_file_sha256": _sha256(prediction_path),
        "prediction_files": prediction_files,
        "prediction_manifest_sha256": prediction.get("prediction_manifest_sha256"),
        "dataset_sha256": _sha256(Path(dataset_path)),
        "assignments_sha256": _sha256(Path(assignments_path)),
        "scorer_id": "score_single_rater_predictions",
        "scorer_source_sha256": _sha256(Path(scorer_source_path)),
        "ground_truth_audit_source_sha256": _sha256(Path(audit_source_path)),
        "comparison_result_sha256": comparison["result_sha256"],
        "score_artifacts": score_artifacts,
        "prediction_rerun_during_scoring": False,
        "model_calls_during_scoring": 0,
        "formal_gold": False,
        "publication_eligible": False,
        "limitations": comparison.get("formal_blockers", []),
    }
    receipt["receipt_sha256"] = _canonical_sha256(receipt, "receipt_sha256")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return receipt


def _verified_receipt(path: Path, hash_field: str) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    expected = payload.get(hash_field)
    if not isinstance(expected, str) or _canonical_sha256(payload, hash_field) != expected:
        raise ValueError(f"receipt hash mismatch: {path}")
    return payload


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_sha256(payload: dict[str, Any], hash_field: str) -> str:
    body = {key: value for key, value in payload.items() if key != hash_field}
    encoded = json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-receipt", required=True)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--evidence-ledger", required=True)
    parser.add_argument("--prediction-receipt", required=True)
    parser.add_argument("--run-root", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--assignments", required=True)
    parser.add_argument("--scores-dir", required=True)
    parser.add_argument("--scorer-source", required=True)
    parser.add_argument("--audit-source", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    receipt = seal_scoring_results(
        audit_receipt_path=args.audit_receipt,
        labels_path=args.labels,
        evidence_ledger_path=args.evidence_ledger,
        prediction_receipt_path=args.prediction_receipt,
        run_root=args.run_root,
        dataset_path=args.dataset,
        assignments_path=args.assignments,
        scores_dir=args.scores_dir,
        scorer_source_path=args.scorer_source,
        audit_source_path=args.audit_source,
        out_path=args.out,
    )
    print(json.dumps({"status": "sealed", "receipt_sha256": receipt["receipt_sha256"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
