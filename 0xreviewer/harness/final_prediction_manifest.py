"""Create and verify a physically label-free Final prediction manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from ..bench.prediction_manifest import (
    PredictionRecord,
    load_prediction_manifest,
    write_prediction_manifest,
)
from ..bench.real_labeled import RealLabeledRecord, load_real_labeled_markdown


def prepare_manifest(
    *,
    source_path: str | Path,
    assignments_path: str | Path,
    out_path: str | Path,
) -> dict[str, Any]:
    assignments = _read_jsonl(assignments_path)
    selected_ids = {
        str(row["submission_id"])
        for row in assignments
        if row.get("cohort") in {"prevalence", "accuracy"}
    }
    source_records = load_real_labeled_markdown(source_path)
    records = [_prediction_record(record) for record in source_records if record.id in selected_ids]
    if len(records) != 151 or {record.id for record in records} != selected_ids:
        raise ValueError("label-free Final manifest must contain the exact 151 assigned projects")
    write_prediction_manifest(out_path, records)
    loaded = load_prediction_manifest(out_path)
    receipt = {
        "schema_version": "label-free-prediction-manifest-receipt-v1",
        "source_sha256": _sha256(source_path),
        "assignments_sha256": _sha256(assignments_path),
        "prediction_manifest_sha256": _sha256(out_path),
        "row_count": len(loaded),
        "claim_count": len({record.claim.id for record in loaded}),
        "forbidden_annotation_fields_absent": True,
    }
    receipt["receipt_sha256"] = _canonical_sha256(receipt)
    receipt_path = Path(out_path).with_suffix(Path(out_path).suffix + ".receipt.json")
    receipt_path.write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return receipt


def prepare_dev_canary_manifest(
    *,
    source_path: str | Path,
    assignments_path: str | Path,
    submission_id: str,
    out_path: str | Path,
) -> dict[str, Any]:
    assignments = _read_jsonl(assignments_path)
    matching = [row for row in assignments if row.get("submission_id") == submission_id]
    if len(matching) != 1 or matching[0].get("cohort") != "excluded":
        raise ValueError("development canary must be one frozen excluded submission")
    source_records = load_real_labeled_markdown(source_path)
    selected = [record for record in source_records if record.id == submission_id]
    if len(selected) != 1:
        raise ValueError("development canary submission is missing from the frozen source")
    write_prediction_manifest(out_path, [_prediction_record(selected[0])])
    loaded = load_prediction_manifest(out_path)
    receipt = {
        "schema_version": "label-free-dev-canary-manifest-receipt-v1",
        "source_sha256": _sha256(source_path),
        "assignments_sha256": _sha256(assignments_path),
        "prediction_manifest_sha256": _sha256(out_path),
        "submission_id": submission_id,
        "cohort": "excluded",
        "row_count": len(loaded),
        "forbidden_annotation_fields_absent": True,
    }
    receipt["receipt_sha256"] = _canonical_sha256(receipt)
    receipt_path = Path(out_path).with_suffix(Path(out_path).suffix + ".receipt.json")
    receipt_path.write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return receipt


def _prediction_record(record: RealLabeledRecord) -> PredictionRecord:
    return PredictionRecord(
        id=record.id,
        source=record.source,
        project=record.project,
        event=record.event,
        award_status=record.award_status,
        project_url=record.project_url,
        repo_url=record.repo_url,
        dependency_clues=record.dependency_clues,
        claim=record.claim,
    )


def verify_manifest(*, manifest_path: str | Path, receipt_path: str | Path) -> dict[str, Any]:
    records = load_prediction_manifest(manifest_path)
    receipt = json.loads(Path(receipt_path).read_text(encoding="utf-8"))
    expected_receipt_hash = receipt.pop("receipt_sha256")
    if _canonical_sha256(receipt) != expected_receipt_hash:
        raise ValueError("prediction manifest receipt hash mismatch")
    if _sha256(manifest_path) != receipt["prediction_manifest_sha256"]:
        raise ValueError("prediction manifest content hash mismatch")
    if len(records) != receipt["row_count"]:
        raise ValueError("prediction manifest row count mismatch")
    return {**receipt, "receipt_sha256": expected_receipt_hash}


def _read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_sha256(payload: dict[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    prepare = subparsers.add_parser("prepare")
    prepare.add_argument("--source", required=True)
    prepare.add_argument("--assignments", required=True)
    prepare.add_argument("--out", required=True)
    canary = subparsers.add_parser("prepare-dev-canary")
    canary.add_argument("--source", required=True)
    canary.add_argument("--assignments", required=True)
    canary.add_argument("--submission-id", required=True)
    canary.add_argument("--out", required=True)
    verify = subparsers.add_parser("verify")
    verify.add_argument("--manifest", required=True)
    verify.add_argument("--receipt", required=True)
    args = parser.parse_args(argv)
    if args.command == "prepare":
        result = prepare_manifest(
            source_path=args.source,
            assignments_path=args.assignments,
            out_path=args.out,
        )
    elif args.command == "prepare-dev-canary":
        result = prepare_dev_canary_manifest(
            source_path=args.source,
            assignments_path=args.assignments,
            submission_id=args.submission_id,
            out_path=args.out,
        )
    else:
        result = verify_manifest(
            manifest_path=args.manifest,
            receipt_path=args.receipt,
        )
    print(json.dumps({"status": "completed", **result}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
