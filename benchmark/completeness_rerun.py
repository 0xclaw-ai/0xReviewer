"""Run and score the post-hoc deterministic evidence-completeness correction.

Prediction and scoring are deliberately separate commands.  ``predict`` reads
only the already sealed label-free cohort; ``score`` verifies the new seal
before opening the committed gold file.  The output is a corrected rerun, not
an untouched-test result.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
from typing import Any

from benchmark.common import (
    PROTOCOL_ID,
    canonical_sha256,
    read_json,
    read_jsonl,
    sha256_file,
    validate_label_free,
    write_json,
    write_jsonl,
)
from benchmark.run import _method_hash, _run_0xreviewer, _verify_prepare
from benchmark.score import _metrics


RUN_ID = "external-cem-3bench-v4-completeness-gate-posthoc"
SOURCE_RUN_ID = "external-cem-3bench-v1"
METHOD_ID = "0xreviewer_atomic"
BENCHMARKS = ("repoexec", "deveval", "appworld")


def predict(root: str | Path) -> dict[str, Any]:
    bench = Path(root).resolve()
    source_results = bench / "results" / SOURCE_RUN_ID
    results = bench / "results" / RUN_ID
    inputs_path = bench / "work" / "private_inputs.jsonl"
    prepare = read_json(source_results / "prepare_receipt.json")
    _verify_prepare(bench, inputs_path, prepare)
    inputs = read_jsonl(inputs_path)
    if len(inputs) != 144:
        raise ValueError("completeness rerun requires the complete sealed 144-case cohort")
    for row in inputs:
        validate_label_free(row)

    method_hash = _method_hash(bench, METHOD_ID)
    rows = [
        _run_0xreviewer(value, method_hash)
        for value in sorted(inputs, key=lambda item: item["case_id"])
    ]
    predictions_path = results / "predictions" / f"{METHOD_ID}.jsonl"
    write_jsonl(predictions_path, rows)

    source_manifest = source_results / "input_manifest.jsonl"
    results.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source_manifest, results / "input_manifest.jsonl")
    shutil.copyfile(
        source_results / "prepare_receipt.json",
        results / "source_prepare_receipt.json",
    )
    addendum = {
        "schema_version": "0xreviewer-completeness-correction-addendum-v1",
        "protocol_id": PROTOCOL_ID,
        "run_id": RUN_ID,
        "source_run_id": SOURCE_RUN_ID,
        "status": "post_hoc_corrected_rerun",
        "disclosure": (
            "The source cohort labels were revealed before this generic completeness "
            "correction; this run is error-correction evidence, not an untouched-test claim."
        ),
        "change": (
            "CEM requires a uniquely recovered callable target or an explicitly declared "
            "non-empty module scope plus a complete deterministic survey route."
        ),
        "project_or_benchmark_specific_rules": False,
        "label_fields_loaded_during_prediction": False,
        "source_private_inputs_sha256": sha256_file(inputs_path),
        "source_input_manifest_sha256": sha256_file(source_manifest),
        "method_hash": method_hash,
    }
    addendum["addendum_sha256"] = canonical_sha256(addendum)
    write_json(results / "protocol_addendum.json", addendum)

    receipt = {
        "schema_version": "0xreviewer-completeness-prediction-receipt-v1",
        "protocol_id": PROTOCOL_ID,
        "run_id": RUN_ID,
        "source_run_id": SOURCE_RUN_ID,
        "method_id": METHOD_ID,
        "method_hash": method_hash,
        "row_count": len(rows),
        "input_sha256": sha256_file(inputs_path),
        "predictions_sha256": sha256_file(predictions_path),
        "runtime_error_count": sum(row["runtime_error_type"] is not None for row in rows),
        "verdict_counts": _counts(row["verdict"] for row in rows),
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "gold_loaded_during_prediction": False,
        "post_hoc_corrected_rerun": True,
    }
    receipt["receipt_sha256"] = canonical_sha256(receipt)
    write_json(results / "prediction_receipt.json", receipt)
    seal = {
        "schema_version": "0xreviewer-completeness-prediction-seal-v1",
        "protocol_id": PROTOCOL_ID,
        "run_id": RUN_ID,
        "method_id": METHOD_ID,
        "row_count": len(rows),
        "predictions_sha256": receipt["predictions_sha256"],
        "receipt_sha256": receipt["receipt_sha256"],
        "addendum_sha256": addendum["addendum_sha256"],
        "gold_loaded_during_prediction": False,
        "sealed_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    seal["seal_sha256"] = canonical_sha256(seal)
    write_json(results / "prediction_seal.json", seal)
    return receipt


def score(root: str | Path) -> dict[str, Any]:
    bench = Path(root).resolve()
    results = bench / "results" / RUN_ID
    source_results = bench / "results" / SOURCE_RUN_ID
    inputs_path = bench / "work" / "private_inputs.jsonl"
    gold_path = bench / "labels" / "gold.jsonl"
    prediction_path = results / "predictions" / f"{METHOD_ID}.jsonl"

    receipt = _verified_self_hash(results / "prediction_receipt.json", "receipt_sha256")
    seal = _verified_self_hash(results / "prediction_seal.json", "seal_sha256")
    addendum = _verified_self_hash(results / "protocol_addendum.json", "addendum_sha256")
    if (
        receipt["gold_loaded_during_prediction"] is not False
        or seal["gold_loaded_during_prediction"] is not False
        or addendum["label_fields_loaded_during_prediction"] is not False
    ):
        raise ValueError("prediction leakage marker is invalid")
    if (
        seal["receipt_sha256"] != receipt["receipt_sha256"]
        or seal["addendum_sha256"] != addendum["addendum_sha256"]
    ):
        raise ValueError("prediction seal does not bind its receipt and protocol addendum")
    if receipt["method_hash"] != _method_hash(bench, METHOD_ID):
        raise ValueError("0xReviewer method changed after prediction")
    if (
        sha256_file(prediction_path) != receipt["predictions_sha256"]
        or receipt["predictions_sha256"] != seal["predictions_sha256"]
    ):
        raise ValueError("completeness prediction seal mismatch")
    if sha256_file(inputs_path) != receipt["input_sha256"]:
        raise ValueError("source label-free inputs changed before scoring")
    if (
        sha256_file(results / "input_manifest.jsonl")
        != addendum["source_input_manifest_sha256"]
    ):
        raise ValueError("copied source input manifest changed before scoring")

    # Gold is opened only after all new prediction artifacts have been verified.
    prepare = read_json(source_results / "prepare_receipt.json")
    if sha256_file(gold_path) != prepare["gold_commitment_sha256"]:
        raise ValueError("source gold commitment mismatch")
    inputs = _by_case(read_jsonl(inputs_path), "inputs")
    predictions = _by_case(read_jsonl(prediction_path), "predictions")
    gold = _by_case(read_jsonl(gold_path), "gold")
    if set(inputs) != set(predictions) or set(inputs) != set(gold):
        raise ValueError("input, prediction, and gold case sets differ")
    for case, row in predictions.items():
        if row["input_sha256"] != inputs[case]["input_sha256"]:
            raise ValueError(f"prediction input binding mismatch: {case}")

    metrics: dict[str, Any] = {}
    for scope in ("overall", *BENCHMARKS):
        cases = (
            set(gold)
            if scope == "overall"
            else {case for case, row in gold.items() if row["benchmark"] == scope}
        )
        metrics[scope] = _metrics(
            [predictions[case] for case in sorted(cases)],
            {case: gold[case] for case in cases},
        )
    summary = {
        "schema_version": "0xreviewer-completeness-score-v1",
        "protocol_id": PROTOCOL_ID,
        "run_id": RUN_ID,
        "source_run_id": SOURCE_RUN_ID,
        "status": "post_hoc_corrected_rerun",
        "method_id": METHOD_ID,
        "row_count": len(gold),
        "prediction_seal_sha256": seal["seal_sha256"],
        "gold_commitment_sha256": prepare["gold_commitment_sha256"],
        "scored_at_utc": datetime.now(timezone.utc).isoformat(),
        "metrics": metrics,
    }
    summary["report_sha256"] = canonical_sha256(summary)
    scores = results / "scores"
    write_json(scores / "metrics.json", summary)
    (scores / "COMPARISON.csv").write_text(
        "scope,n,exact_accuracy,macro_f1,coverage,cem_f1,inc_f1\n"
        + "".join(
            (
                f"{scope},{value['n']},{value['exact_accuracy']['value']:.12f},"
                f"{value['macro_f1']:.12f},{value['non_inc_coverage']['value']:.12f},"
                f"{value['strict_cem']['f1']:.12f},"
                f"{_class_f1(value['confusion'], 'inc'):.12f}\n"
            )
            for scope, value in metrics.items()
        ),
        encoding="utf-8",
        newline="\n",
    )
    return summary


def _verified_self_hash(path: Path, field: str) -> dict[str, Any]:
    value = read_json(path)
    expected = value.pop(field)
    try:
        if canonical_sha256(value) != expected:
            raise ValueError(f"self-hash mismatch: {path}")
    finally:
        value[field] = expected
    return value


def _by_case(rows: list[dict[str, Any]], name: str) -> dict[str, dict[str, Any]]:
    output: dict[str, dict[str, Any]] = {}
    for row in rows:
        case = str(row["case_id"])
        if case in output:
            raise ValueError(f"{name} contains duplicate case {case}")
        output[case] = row
    return output


def _counts(values: Any) -> dict[str, int]:
    output: dict[str, int] = {}
    for value in values:
        output[str(value)] = output.get(str(value), 0) + 1
    return dict(sorted(output.items()))


def _class_f1(confusion: dict[str, dict[str, int]], label: str) -> float:
    tp = confusion[label][label]
    fp = sum(confusion[gold][label] for gold in confusion if gold != label)
    fn = sum(count for guess, count in confusion[label].items() if guess != label)
    denominator = 2 * tp + fp + fn
    return 2 * tp / denominator if denominator else 0.0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("predict", "score"))
    parser.add_argument("--root", default="benchmark")
    args = parser.parse_args(argv)
    result = predict(args.root) if args.command == "predict" else score(args.root)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
