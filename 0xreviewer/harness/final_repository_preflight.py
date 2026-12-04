"""Label-free repository materialization preflight for the frozen Final-151 cohort."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

from ..bench.prediction_manifest import load_prediction_manifest
from ..bench.repos import materialize_pinned_repos_for_records
from .submission_time_pins import load_cohort_repository_availability


def run_preflight(
    *,
    prediction_manifest_path: str | Path,
    assignments_path: str | Path,
    repo_pins_path: str | Path,
    availability_manifest_path: str | Path,
    repo_cache_dir: str | Path,
    fallback_cache_dir: str | Path,
    out_path: str | Path,
    workers: int = 8,
) -> dict[str, Any]:
    records = load_prediction_manifest(prediction_manifest_path)
    assignments = _read_jsonl(assignments_path)
    cohort_by_id = {
        str(row["submission_id"]): str(row["cohort"])
        for row in assignments
        if row.get("cohort") in {"prevalence", "accuracy"}
    }
    if len(records) != 151 or {record.id for record in records} != set(cohort_by_id):
        raise ValueError("preflight requires the exact label-free Final-151 manifest")
    if Counter(cohort_by_id.values()) != {"prevalence": 50, "accuracy": 101}:
        raise ValueError("frozen Final-151 cohort sizes changed")

    availability_path = Path(availability_manifest_path).resolve()
    availability_manifest, availability_rows = load_cohort_repository_availability(
        manifest_path=availability_path,
        workspace_root=availability_path.parents[5],
    )
    unavailable = {
        str(row["submission_id"])
        for row in availability_rows
        if row["repository_status"] == "unavailable_submission_time"
    }
    rows = materialize_pinned_repos_for_records(
        records,
        repo_cache_dir,
        repo_pins_path=repo_pins_path,
        fallback_cache_dir=fallback_cache_dir,
        unavailable_submission_ids=unavailable,
        workers=workers,
        snapshot_policy="static",
    )
    by_id: dict[str, list[dict[str, Any]]] = {}
    fallback_root = Path(fallback_cache_dir).resolve()
    fallback_count = 0
    for row in rows:
        if row.local_path is not None:
            try:
                Path(row.local_path).resolve().relative_to(fallback_root)
            except ValueError:
                pass
            else:
                fallback_count += 1
        by_id.setdefault(row.submission_id, []).append(
            {
                "repo_index": row.repo_index,
                "canonical_url": row.canonical_url,
                "status": row.status,
                "error": row.error,
                "projection": (
                    "fallback"
                    if row.local_path
                    and Path(row.local_path).resolve().is_relative_to(fallback_root)
                    else "primary"
                ),
            }
        )
    unexpected = {
        submission_id: items
        for submission_id, items in by_id.items()
        if submission_id not in unavailable and any(item["status"] != "available" for item in items)
    }
    payload: dict[str, Any] = {
        "schema_version": "final-151-label-free-repository-preflight-v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "prediction_manifest_sha256": _sha256(prediction_manifest_path),
        "assignments_sha256": _sha256(assignments_path),
        "repo_pins_sha256": _sha256(repo_pins_path),
        "repository_availability_manifest_sha256": availability_manifest["manifest_sha256"],
        "snapshot_policy": "static",
        "label_artifact_loaded": False,
        "submission_count": len(records),
        "repository_row_count": len(rows),
        "frozen_unavailable_submission_ids": sorted(unavailable),
        "materialization_status_counts": dict(sorted(Counter(row.status for row in rows).items())),
        "fallback_repository_count": fallback_count,
        "unexpected_failure_count": len(unexpected),
        "unexpected_failures": unexpected,
        "repositories": dict(sorted(by_id.items())),
    }
    payload["receipt_sha256"] = _canonical_sha256(payload)
    destination = Path(out_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return payload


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
    parser.add_argument("--prediction-manifest", required=True)
    parser.add_argument("--assignments", required=True)
    parser.add_argument("--repo-pins", required=True)
    parser.add_argument("--repository-availability", required=True)
    parser.add_argument("--repo-cache-dir", required=True)
    parser.add_argument("--fallback-cache-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)
    result = run_preflight(
        prediction_manifest_path=args.prediction_manifest,
        assignments_path=args.assignments,
        repo_pins_path=args.repo_pins,
        availability_manifest_path=args.repository_availability,
        repo_cache_dir=args.repo_cache_dir,
        fallback_cache_dir=args.fallback_cache_dir,
        out_path=args.out,
        workers=args.workers,
    )
    print(
        json.dumps(
            {
                "status": "completed",
                "unexpected_failure_count": result["unexpected_failure_count"],
                "receipt_sha256": result["receipt_sha256"],
            },
            sort_keys=True,
        )
    )
    return 0 if result["unexpected_failure_count"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
