import hashlib
from importlib import import_module
import json
from pathlib import Path

import pytest

_combined_prediction_receipt = import_module("0xreviewer.harness.combined_prediction_receipt")

_canonical_sha256 = _combined_prediction_receipt._canonical_sha256
seal_combined_predictions = _combined_prediction_receipt.seal_combined_predictions


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _parent(root: Path, method: str, *, manifest: str = "shared") -> Path:
    methods = []
    for cohort in ("prevalence", "accuracy"):
        path = root / "predictions" / f"{method}__{cohort}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f'{{"cohort":"{cohort}"}}\n', encoding="utf-8", newline="\n")
        methods.append(
            {
                "method_id": method,
                "cohort": cohort,
                "path": f"predictions/{path.name}",
                "row_count": 1,
                "sha256": _sha(path),
            }
        )
    receipt = {
        "prediction_manifest_sha256": manifest,
        "assignments_sha256": "assignments",
        "method_config_sha256": "config",
        "repo_pins_sha256": "pins",
        "repository_availability_manifest_sha256": "availability",
        "methods": methods,
    }
    receipt["receipt_sha256"] = _canonical_sha256(receipt)
    receipt_path = root / "prediction_receipt.json"
    receipt_path.write_text(json.dumps(receipt), encoding="utf-8", newline="\n")
    return receipt_path


def test_combined_receipt_binds_disjoint_parent_methods(tmp_path: Path) -> None:
    combined = tmp_path / "combined"
    first_root = combined / "provenance" / "first"
    second_root = combined / "provenance" / "second"
    first = _parent(first_root, "alpha")
    second = _parent(second_root, "beta")
    predictions = combined / "predictions"
    predictions.mkdir(parents=True)
    for root, method in ((first_root, "alpha"), (second_root, "beta")):
        for cohort in ("prevalence", "accuracy"):
            source = root / "predictions" / f"{method}__{cohort}.jsonl"
            (predictions / source.name).write_bytes(source.read_bytes())

    receipt = seal_combined_predictions(
        sources=(f"{first}::{first_root}::alpha", f"{second}::{second_root}::beta"),
        predictions_dir=predictions,
        out_path=combined / "prediction_receipt.json",
    )

    assert {item["method_id"] for item in receipt["methods"]} == {"alpha", "beta"}
    assert receipt["prediction_content_modified"] is False
    assert len(receipt["parent_prediction_receipts"]) == 2
    assert all(
        not Path(item["path"]).is_absolute()
        for item in receipt["parent_prediction_receipts"]
    )


def test_combined_receipt_rejects_mismatched_frozen_inputs(tmp_path: Path) -> None:
    first_root = tmp_path / "first"
    second_root = tmp_path / "second"
    first = _parent(first_root, "alpha", manifest="first")
    second = _parent(second_root, "beta", manifest="second")
    predictions = tmp_path / "combined" / "predictions"
    predictions.mkdir(parents=True)

    with pytest.raises(ValueError, match="same frozen inputs"):
        seal_combined_predictions(
            sources=(f"{first}::{first_root}::alpha", f"{second}::{second_root}::beta"),
            predictions_dir=predictions,
            out_path=tmp_path / "combined" / "prediction_receipt.json",
        )
