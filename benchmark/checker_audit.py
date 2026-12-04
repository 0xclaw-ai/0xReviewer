from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from benchmark.checker_common import (
    canonical_sha256,
    read_jsonl,
    sha256_file,
    write_json,
)


_SECRET_PATTERNS = (
    re.compile(r"DEEPSEEK_API_KEY\s*="),
    re.compile(r"OPENAI_API_KEY\s*="),
    re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b"),
)


def _contains_secret(text: str) -> bool:
    return any(pattern.search(text) for pattern in _SECRET_PATTERNS)


def _verify_run(root: Path, run_id: str, expected_rows: int) -> dict[str, Any]:
    run = root / "results" / run_id
    manifest_path = run / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    stored_seal = manifest.pop("seal_sha256")
    if canonical_sha256(manifest) != stored_seal:
        raise ValueError(f"run manifest seal mismatch: {run_id}")
    prediction_counts: dict[str, int] = {}
    id_sets: list[set[str]] = []
    for method, expected_hash in manifest["prediction_files"].items():
        path = run / "predictions" / f"{method}.jsonl"
        if sha256_file(path) != expected_hash:
            raise ValueError(f"prediction hash mismatch: {run_id}/{method}")
        rows = read_jsonl(path)
        if len(rows) != expected_rows:
            raise ValueError(f"row count mismatch: {run_id}/{method}")
        ids = {str(row["case_id"]) for row in rows}
        if len(ids) != expected_rows:
            raise ValueError(f"duplicate IDs: {run_id}/{method}")
        id_sets.append(ids)
        prediction_counts[method] = len(rows)
    if any(ids != id_sets[0] for ids in id_sets[1:]):
        raise ValueError(f"method ID sets differ: {run_id}")

    score_path = run / "scores" / "metrics.json"
    score = json.loads(score_path.read_text(encoding="utf-8"))
    score_seal = score.pop("score_seal_sha256")
    if canonical_sha256(score) != score_seal:
        raise ValueError(f"score seal mismatch: {run_id}")
    return {
        "run_id": run_id,
        "prediction_counts": prediction_counts,
        "run_manifest_sha256": sha256_file(manifest_path),
        "run_seal_sha256": stored_seal,
        "score_sha256": sha256_file(score_path),
        "score_seal_sha256": score_seal,
        "method_id_sets_identical": True,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(Path(__file__).resolve().parent))
    args = parser.parse_args()
    root = Path(args.root).resolve()
    result_files = [path for path in (root / "results").rglob("*") if path.is_file()]
    leaks: list[str] = []
    for path in result_files:
        if path.suffix.casefold() not in {".json", ".jsonl", ".csv", ".md", ".txt"}:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        if _contains_secret(text):
            leaks.append(path.relative_to(root).as_posix())
    if leaks:
        raise ValueError(f"potential secret material in result files: {leaks}")
    payload = {
        "schema_version": "0xreviewer-packaged-checker-audit-v1",
        "runs": [
            _verify_run(root, "external-cem-3bench-v3-packaged-checkers", 144),
            _verify_run(root, "final-151-packaged-checkers-20260724-v1", 151),
        ],
        "secret_scan": {
            "file_count": len(result_files),
            "forbidden_patterns_absent": True,
        },
        "auditor_sha256": sha256_file(Path(__file__)),
    }
    payload["audit_seal_sha256"] = canonical_sha256(payload)
    write_json(root / "results" / "PACKAGED_CHECKER_AUDIT.json", payload)
    print(json.dumps(payload, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
