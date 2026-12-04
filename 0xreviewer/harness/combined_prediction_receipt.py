"""Seal a method-disjoint combination of already sealed prediction receipts."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Sequence


SCHEMA_VERSION = "final-151-combined-prediction-receipt-v1"
_COMMON_FIELDS = (
    "prediction_manifest_sha256",
    "assignments_sha256",
    "method_config_sha256",
    "repo_pins_sha256",
    "repository_availability_manifest_sha256",
)


def seal_combined_predictions(
    *,
    sources: Sequence[str],
    predictions_dir: str | Path,
    out_path: str | Path,
) -> dict[str, Any]:
    """Verify selected methods from disjoint parent receipts and seal their shared directory."""

    target_dir = Path(predictions_dir)
    output = Path(out_path)
    bindings: dict[str, Any] | None = None
    parents: list[dict[str, Any]] = []
    methods: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()

    parsed_sources = []
    for raw in sources:
        receipt_path, run_root, selected = _source(raw)
        parent = _verified_receipt(receipt_path)
        current = {field: parent.get(field) for field in _COMMON_FIELDS}
        if bindings is None:
            bindings = current
        elif current != bindings:
            raise ValueError("parent prediction receipts do not bind the same frozen inputs")
        parsed_sources.append((receipt_path, run_root, selected, parent))

    for receipt_path, run_root, selected, parent in parsed_sources:
        parent_methods = parent.get("methods", [])
        available = {str(item["method_id"]) for item in parent_methods}
        missing = set(selected) - available
        if missing:
            raise ValueError(f"selected methods are absent from parent receipt: {sorted(missing)}")
        selected_rows = [item for item in parent_methods if item["method_id"] in selected]
        for item in selected_rows:
            method_id = str(item["method_id"])
            cohort = str(item["cohort"])
            key = (method_id, cohort)
            if key in seen:
                raise ValueError(f"duplicate method/cohort across parent receipts: {key}")
            seen.add(key)
            source_prediction = run_root / str(item["path"])
            target_prediction = target_dir / source_prediction.name
            expected = str(item["sha256"])
            if _sha256(source_prediction) != expected:
                raise ValueError(f"parent prediction hash changed: {source_prediction}")
            if _sha256(target_prediction) != expected:
                raise ValueError(f"combined prediction does not match parent: {target_prediction}")
            methods.append(
                {
                    "method_id": method_id,
                    "cohort": cohort,
                    "path": target_prediction.relative_to(output.parent).as_posix(),
                    "row_count": int(item["row_count"]),
                    "sha256": expected,
                    "judge_id": item.get("judge_id"),
                    "backbone_id": item.get("backbone_id"),
                    "prompt_hash": item.get("prompt_hash"),
                    "provider_response_models": item.get("provider_response_models", []),
                    "runtime_error_counts": item.get("runtime_error_counts", {}),
                    "verdict_counts": item.get("verdict_counts", {}),
                    "source_prediction_receipt_sha256": parent["receipt_sha256"],
                }
            )
        parents.append(
            {
                "path": _portable_path(receipt_path, output.parent),
                "file_sha256": _sha256(receipt_path),
                "receipt_sha256": parent["receipt_sha256"],
                "selected_methods": sorted(selected),
            }
        )

    if not methods:
        raise ValueError("no prediction methods were selected")
    cohorts_by_method: dict[str, set[str]] = {}
    for item in methods:
        cohorts_by_method.setdefault(item["method_id"], set()).add(item["cohort"])
    incomplete = {
        method_id: sorted(cohorts)
        for method_id, cohorts in cohorts_by_method.items()
        if cohorts != {"accuracy", "prevalence"}
    }
    if incomplete:
        raise ValueError(f"combined methods lack a complete cohort pair: {incomplete}")

    receipt: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        **(bindings or {}),
        "parent_prediction_receipts": parents,
        "methods": sorted(methods, key=lambda item: (item["method_id"], item["cohort"])),
        "prediction_content_modified": False,
        "combination_policy": "method-disjoint sealed artifacts; no row-level selection",
    }
    receipt["receipt_sha256"] = _canonical_sha256(receipt)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return receipt


def _source(raw: str) -> tuple[Path, Path, tuple[str, ...]]:
    parts = raw.split("::")
    if len(parts) != 3 or not all(parts):
        raise ValueError("source must be RECEIPT::RUN_ROOT::METHOD[,METHOD...]")
    methods = tuple(dict.fromkeys(item.strip() for item in parts[2].split(",") if item.strip()))
    if not methods:
        raise ValueError("source selected no methods")
    return Path(parts[0]), Path(parts[1]), methods


def _verified_receipt(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    expected = payload.get("receipt_sha256")
    if not isinstance(expected, str) or _canonical_sha256(payload) != expected:
        raise ValueError(f"prediction receipt hash mismatch: {path}")
    return payload


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _portable_path(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(path)


def _canonical_sha256(payload: dict[str, Any]) -> str:
    body = {key: value for key, value in payload.items() if key != "receipt_sha256"}
    encoded = json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", action="append", required=True, dest="sources")
    parser.add_argument("--predictions-dir", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    receipt = seal_combined_predictions(
        sources=args.sources,
        predictions_dir=args.predictions_dir,
        out_path=args.out,
    )
    print(json.dumps({"status": "sealed", "receipt_sha256": receipt["receipt_sha256"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
