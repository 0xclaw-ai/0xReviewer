"""Fresh-process runtime measurement for the final external 0xReviewer predictor.

The benchmark deliberately starts from the frozen, label-free 144-case inputs. It does
not open gold, reuse prediction rows, download upstream datasets, or rebuild benchmark
adapters. Each measured trial runs in a new Python process and executes the final v4
deterministic predictor over every case.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any, Iterable

from benchmark.common import (
    canonical_json,
    canonical_sha256,
    read_json,
    read_jsonl,
    sha256_file,
    validate_label_free,
    write_json,
    write_jsonl,
)
from benchmark.run import _method_hash, _run_0xreviewer, _verify_prepare


RUN_ID = "external-cem-3bench-v4-runtime-remeasurement-v1"
SOURCE_RUN_ID = "external-cem-3bench-v1"
FINAL_RUN_ID = "external-cem-3bench-v4-completeness-gate-posthoc"
METHOD_ID = "0xreviewer_atomic"
ROW_COUNT = 144
DEFAULT_WARMUPS = 1
DEFAULT_TRIALS = 10


def semantic_prediction_sha256(rows: Iterable[dict[str, Any]]) -> str:
    """Hash predictions while excluding non-semantic per-row timing."""
    semantic = []
    for row in rows:
        value = dict(row)
        value.pop("runtime_ms", None)
        semantic.append(value)
    return canonical_sha256(semantic)


def summarize(values: list[float]) -> dict[str, float]:
    if not values:
        raise ValueError("cannot summarize an empty timing sample")
    ordered = sorted(values)
    return {
        "mean": statistics.fmean(ordered),
        "median": statistics.median(ordered),
        "stdev": statistics.stdev(ordered) if len(ordered) > 1 else 0.0,
        "min": ordered[0],
        "max": ordered[-1],
        "p95_nearest_rank": ordered[math.ceil(0.95 * len(ordered)) - 1],
    }


def run_trial(bench: Path, predictions_out: Path) -> dict[str, Any]:
    """Execute one label-free v4 prediction trial inside the current process."""
    pipeline_started = time.perf_counter()
    source = bench / "results" / SOURCE_RUN_ID
    inputs_path = bench / "work" / "private_inputs.jsonl"
    prepare = read_json(source / "prepare_receipt.json")
    _verify_prepare(bench, inputs_path, prepare)
    inputs = read_jsonl(inputs_path)
    if len(inputs) != ROW_COUNT:
        raise ValueError(f"runtime benchmark requires exactly {ROW_COUNT} inputs")
    for row in inputs:
        validate_label_free(row)
    method_hash = _method_hash(bench, METHOD_ID)
    validation_finished = time.perf_counter()

    prediction_started = time.perf_counter()
    rows = [
        _run_0xreviewer(value, method_hash)
        for value in sorted(inputs, key=lambda item: item["case_id"])
    ]
    prediction_finished = time.perf_counter()
    write_jsonl(predictions_out, rows)
    serialization_finished = time.perf_counter()

    return {
        "schema_version": "0xreviewer-runtime-trial-v1",
        "run_id": RUN_ID,
        "method_id": METHOD_ID,
        "row_count": len(rows),
        "input_sha256": sha256_file(inputs_path),
        "method_hash": method_hash,
        "predictions_sha256": sha256_file(predictions_out),
        "semantic_predictions_sha256": semantic_prediction_sha256(rows),
        "verdict_counts": dict(sorted(Counter(row["verdict"] for row in rows).items())),
        "runtime_error_count": sum(
            row["runtime_error_type"] is not None for row in rows
        ),
        "input_validation_ms": (validation_finished - pipeline_started) * 1000,
        "prediction_loop_ms": (prediction_finished - prediction_started) * 1000,
        "serialization_ms": (serialization_finished - prediction_finished) * 1000,
        "pipeline_wall_ms": (serialization_finished - pipeline_started) * 1000,
        "per_case_core_ms_total": sum(float(row["runtime_ms"]) for row in rows),
        "gold_loaded_during_prediction": False,
        "existing_predictions_reused": False,
    }


def measure(
    bench: Path,
    out_dir: Path,
    *,
    warmups: int = DEFAULT_WARMUPS,
    trials: int = DEFAULT_TRIALS,
) -> dict[str, Any]:
    if warmups < 0 or trials < 1:
        raise ValueError("warmups must be non-negative and trials must be positive")
    bench = bench.resolve()
    out_dir = out_dir.resolve()
    repo = bench.parent
    final_run = bench / "results" / FINAL_RUN_ID
    final_receipt = _verified_self_hash(
        final_run / "prediction_receipt.json", "receipt_sha256"
    )
    formal_rows = read_jsonl(final_run / "predictions" / f"{METHOD_ID}.jsonl")
    expected_semantic_sha256 = semantic_prediction_sha256(formal_rows)
    expected_method_hash = _method_hash(bench, METHOD_ID)
    if final_receipt["method_hash"] != expected_method_hash:
        raise ValueError("current final method does not match the sealed v4 method")
    if final_receipt["row_count"] != ROW_COUNT or len(formal_rows) != ROW_COUNT:
        raise ValueError("sealed v4 prediction count is not 144")

    measured: list[dict[str, Any]] = []
    warmup_records: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="0xreviewer-runtime-") as temporary:
        temp = Path(temporary)
        for index in range(warmups + trials):
            predictions_out = temp / f"trial-{index:02d}.jsonl"
            command = [
                sys.executable,
                "-m",
                "benchmark.runtime_benchmark",
                "_trial",
                "--root",
                str(bench),
                "--predictions-out",
                str(predictions_out),
            ]
            process_started = time.perf_counter()
            completed = subprocess.run(
                command,
                cwd=repo,
                check=True,
                capture_output=True,
                text=True,
            )
            process_wall_ms = (time.perf_counter() - process_started) * 1000
            record = json.loads(completed.stdout.strip().splitlines()[-1])
            record["process_wall_ms"] = process_wall_ms
            record["trial_index"] = index - warmups if index >= warmups else index
            record["excluded_warmup"] = index < warmups
            if record["semantic_predictions_sha256"] != expected_semantic_sha256:
                raise ValueError("fresh trial differs semantically from sealed v4 predictions")
            if (
                record["method_hash"] != expected_method_hash
                or record["runtime_error_count"] != 0
                or record["gold_loaded_during_prediction"] is not False
                or record["existing_predictions_reused"] is not False
            ):
                raise ValueError("fresh runtime trial failed its provenance checks")
            if index < warmups:
                warmup_records.append(record)
            else:
                measured.append(record)

    timing_fields = (
        "process_wall_ms",
        "pipeline_wall_ms",
        "input_validation_ms",
        "prediction_loop_ms",
        "serialization_ms",
        "per_case_core_ms_total",
    )
    summary = {
        field: summarize([float(record[field]) for record in measured])
        for field in timing_fields
    }
    paper_runtime_seconds = summary["process_wall_ms"]["median"] / 1000
    manifest: dict[str, Any] = {
        "schema_version": "0xreviewer-runtime-measurement-v1",
        "run_id": RUN_ID,
        "source_run_id": FINAL_RUN_ID,
        "method_id": METHOD_ID,
        "protocol": {
            "case_count": ROW_COUNT,
            "warmups_excluded": warmups,
            "measured_fresh_process_trials": trials,
            "primary_measure": "median fresh-process prediction-stage wall-clock",
            "input_state": "frozen label-free inputs with local case artifacts materialized",
            "included": (
                "new Python process, imports, input receipt verification, label-free input "
                "loading and validation, final v4 deterministic prediction, and serialization"
            ),
            "excluded": (
                "external benchmark download, benchmark-adapter/gold construction, scoring, "
                "and manuscript table generation"
            ),
            "os_filesystem_cache": "not flushed",
            "gold_loaded_during_prediction": False,
            "existing_predictions_reused": False,
        },
        "paper_runtime_seconds": paper_runtime_seconds,
        "summary_ms": summary,
        "trials": measured,
        "excluded_warmup_trials": warmup_records,
        "provenance": {
            "input_sha256": final_receipt["input_sha256"],
            "method_hash": expected_method_hash,
            "formal_prediction_receipt_sha256": final_receipt["receipt_sha256"],
            "formal_semantic_predictions_sha256": expected_semantic_sha256,
        },
        "environment": {
            "platform": platform.platform(),
            "architecture": platform.machine(),
            "processor": platform.processor(),
            "logical_cpu_count": os.cpu_count(),
            "python_version": platform.python_version(),
            "python_executable_name": Path(sys.executable).name,
        },
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "COMPARISON.csv"
    markdown_path = out_dir / "COMPARISON.md"
    _write_csv(csv_path, manifest)
    _write_markdown(markdown_path, manifest)
    manifest["artifacts"] = {
        "comparison_csv_sha256": sha256_file(csv_path),
        "comparison_markdown_sha256": sha256_file(markdown_path),
    }
    manifest["manifest_sha256"] = canonical_sha256(manifest)
    write_json(out_dir / "manifest.json", manifest)
    return manifest


def _write_csv(path: Path, manifest: dict[str, Any]) -> None:
    summary = manifest["summary_ms"]
    header = (
        "method,n,trials,warmups_excluded,scope,process_wall_median_s,"
        "process_wall_mean_s,process_wall_stdev_s,process_wall_min_s,"
        "process_wall_max_s,pipeline_median_s,prediction_loop_median_s,"
        "core_runtime_median_s,process_wall_median_ms_per_case\n"
    )
    process = summary["process_wall_ms"]
    row = (
        f"{METHOD_ID},{ROW_COUNT},"
        f"{manifest['protocol']['measured_fresh_process_trials']},"
        f"{manifest['protocol']['warmups_excluded']},"
        "fresh-process label-free prediction,"
        f"{process['median'] / 1000:.6f},{process['mean'] / 1000:.6f},"
        f"{process['stdev'] / 1000:.6f},{process['min'] / 1000:.6f},"
        f"{process['max'] / 1000:.6f},"
        f"{summary['pipeline_wall_ms']['median'] / 1000:.6f},"
        f"{summary['prediction_loop_ms']['median'] / 1000:.6f},"
        f"{summary['per_case_core_ms_total']['median'] / 1000:.6f},"
        f"{process['median'] / ROW_COUNT:.6f}\n"
    )
    path.write_text(header + row, encoding="utf-8", newline="\n")


def _write_markdown(path: Path, manifest: dict[str, Any]) -> None:
    summary = manifest["summary_ms"]
    process = summary["process_wall_ms"]
    text = (
        "# Final v4 runtime remeasurement\n\n"
        "The primary value is the median wall-clock time of ten measured fresh Python "
        "processes after one excluded warm-up. Each process verifies and loads the frozen "
        "label-free 144-case input, runs final v4 deterministic prediction, and serializes "
        "fresh predictions. Gold and existing prediction rows are not loaded. External "
        "benchmark download, benchmark-adapter/gold construction, and scoring are excluded.\n\n"
        "| Method | Cases | Trials | Median wall-clock (s) | Mean ± SD (s) | "
        "Min–max (s) | Median per case (ms) |\n"
        "|---|---:|---:|---:|---:|---:|---:|\n"
        f"| 0xReviewer v4 | {ROW_COUNT} | "
        f"{manifest['protocol']['measured_fresh_process_trials']} | "
        f"{process['median'] / 1000:.3f} | "
        f"{process['mean'] / 1000:.3f} ± {process['stdev'] / 1000:.3f} | "
        f"{process['min'] / 1000:.3f}–{process['max'] / 1000:.3f} | "
        f"{process['median'] / ROW_COUNT:.3f} |\n\n"
        "Breakdown medians: "
        f"prediction pipeline {summary['pipeline_wall_ms']['median'] / 1000:.3f} s; "
        f"prediction loop {summary['prediction_loop_ms']['median'] / 1000:.3f} s; "
        "summed per-case core timers "
        f"{summary['per_case_core_ms_total']['median'] / 1000:.3f} s.\n"
    )
    path.write_text(text, encoding="utf-8", newline="\n")


def _verified_self_hash(path: Path, field: str) -> dict[str, Any]:
    value = read_json(path)
    expected = value.pop(field)
    try:
        if canonical_sha256(value) != expected:
            raise ValueError(f"self-hash mismatch: {path}")
    finally:
        value[field] = expected
    return value


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("--root", default="benchmark")
    run.add_argument(
        "--out-dir",
        default=f"benchmark/results/efficiency/{RUN_ID}",
    )
    run.add_argument("--warmups", type=int, default=DEFAULT_WARMUPS)
    run.add_argument("--trials", type=int, default=DEFAULT_TRIALS)
    trial = commands.add_parser("_trial")
    trial.add_argument("--root", required=True)
    trial.add_argument("--predictions-out", required=True)
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    if args.command == "_trial":
        result = run_trial(Path(args.root), Path(args.predictions_out))
        print(canonical_json(result))
        return
    result = measure(
        Path(args.root),
        Path(args.out_dir),
        warmups=args.warmups,
        trials=args.trials,
    )
    print(canonical_json(result))


if __name__ == "__main__":
    main()
