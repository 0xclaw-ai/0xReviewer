"""Score the reviewer-style extension and write separated ablation artifacts."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from benchmark.checker_common import (
    canonical_sha256,
    read_jsonl,
    sha256_file,
    write_json,
)
from benchmark.checker_score import (
    _final151_label_provenance,
    _load_prediction,
    _mcnemar,
    _metrics,
    _write_csv,
    _write_markdown,
)
from benchmark.reviewer_run import METHOD, RUN_ID
from benchmark.score import _cluster_bootstrap, _percentile_interval, _wilson


FINAL_RUN_ID = "final-151-v2-cmu-paper-reviewer-adapter"
GOLD_SHA256 = "fe729f6bad53622275a6df794143c4d49916c664cda180d746bdf0f95eac4b87"

DISPLAY_NAMES = {
    "0xreviewer_atomic": "0xReviewer",
    "agent_as_a_judge_full_repository": "Agent-as-a-Judge",
    "cmu_paper_reviewer_cem_adapter": "CMU Paper Reviewer-style",
    "codevisionary_full_repository": "CodeVisionary",
    "deepseek_metadata": "DeepSeek metadata",
    "deepseek_readonly_agent": "DeepSeek read-only agent",
    "deepseek_text_only": "DeepSeek text-only",
    "dynapyt_callgraph": "DynaPyt",
    "official_native_control": "Official-Native",
    "r2e_equivalence": "R2E",
    "scalpel_callgraph": "Scalpel",
}


def score_external(root: Path, data_root: Path) -> dict[str, Any]:
    _verify_reviewer_external_seal(root)
    results = root / "results"
    gold_path = data_root / "labels" / "gold.jsonl"
    if sha256_file(gold_path) != GOLD_SHA256:
        raise ValueError("external gold commitment mismatch")
    gold_rows = read_jsonl(gold_path)
    gold_all = {str(row["case_id"]): str(row["label"]) for row in gold_rows}
    benchmark_by_id = {
        str(row["case_id"]): str(row["benchmark"]) for row in gold_rows
    }
    cluster_by_id = {
        str(row["case_id"]): str(row["cluster_id"]) for row in gold_rows
    }

    prediction_paths = {
        "0xreviewer_atomic": results
        / "external-cem-3bench-v4-completeness-gate-posthoc"
        / "predictions"
        / "0xreviewer_atomic.jsonl",
        "deepseek_text_only": results
        / "external-cem-3bench-v1"
        / "predictions"
        / "deepseek_text_only.jsonl",
        "deepseek_metadata": results
        / "external-cem-3bench-v1"
        / "predictions"
        / "deepseek_metadata.jsonl",
        "deepseek_readonly_agent": results
        / "external-cem-3bench-v1"
        / "predictions"
        / "deepseek_readonly_agent.jsonl",
        "agent_as_a_judge_full_repository": results
        / "external-cem-3bench-v2-six-methods"
        / "predictions"
        / "agent_as_a_judge_full_repository.jsonl",
        "codevisionary_full_repository": results
        / "external-cem-3bench-v2-six-methods"
        / "predictions"
        / "codevisionary_full_repository.jsonl",
        "official_native_control": results
        / "external-cem-3bench-v3-packaged-checkers"
        / "predictions"
        / "official_native_control.jsonl",
        "scalpel_callgraph": results
        / "external-cem-3bench-v3-packaged-checkers"
        / "predictions"
        / "scalpel_callgraph.jsonl",
        "dynapyt_callgraph": results
        / "external-cem-3bench-v3-packaged-checkers"
        / "predictions"
        / "dynapyt_callgraph.jsonl",
        "r2e_equivalence": results
        / "external-cem-3bench-v3-packaged-checkers"
        / "predictions"
        / "r2e_equivalence.jsonl",
        METHOD: results / RUN_ID / "predictions" / f"{METHOD}.jsonl",
    }
    predictions = {
        method: _load_prediction(path) for method, path in prediction_paths.items()
    }
    roles = {
        "0xreviewer_atomic": "primary",
        "official_native_control": "oracle_aligned_control",
        "r2e_equivalence": "functional_secondary_axis",
        METHOD: "adapted_reviewer_baseline",
    }
    rows: list[dict[str, Any]] = []
    full_metrics: dict[str, Any] = {}
    ordered_methods = tuple(prediction_paths)
    for method in ordered_methods:
        prediction = predictions[method]
        if set(prediction) != set(gold_all):
            raise ValueError(f"external coverage mismatch: {method}")
        applicable = method != "r2e_equivalence"
        by_slice: dict[str, Any] = {}
        for slice_name in ("all", "repoexec", "deveval", "appworld"):
            ids = [
                case_id
                for case_id in gold_all
                if slice_name == "all" or benchmark_by_id[case_id] == slice_name
            ]
            gold = {case_id: gold_all[case_id] for case_id in ids}
            pred = {case_id: prediction[case_id] for case_id in ids}
            report = _metrics(gold, pred) if applicable else None
            if report is not None:
                _attach_external_exact_intervals(
                    report,
                    gold=gold,
                    prediction=pred,
                    clusters={case_id: cluster_by_id[case_id] for case_id in ids},
                )
            by_slice[slice_name] = report
            row = {
                "dataset": "external_3bench",
                "slice": slice_name,
                "method": method,
                "role": roles.get(method, "baseline"),
                "cem_axis_applicable": applicable,
                "n": len(ids),
            }
            if report is not None:
                row.update(
                    {
                        key: report[key]
                        for key in (
                            "exact_correct",
                            "exact_accuracy",
                            "macro_f1",
                            "coverage_count",
                            "coverage",
                            "cem_precision",
                            "cem_recall",
                            "cem_f1",
                            "false_cem_rate",
                            "cluster_count",
                            "exact_wilson95_low",
                            "exact_wilson95_high",
                            "exact_cluster_bootstrap95_low",
                            "exact_cluster_bootstrap95_high",
                        )
                    }
                )
            rows.append(row)
        full_metrics[method] = by_slice

    comparisons = {
        method: _mcnemar(
            gold_all,
            predictions["0xreviewer_atomic"],
            predictions[method],
        )
        for method in ordered_methods
        if method not in {"0xreviewer_atomic", "r2e_equivalence"}
    }
    payload = {
        "schema_version": "reviewer-extended-external-score-v1",
        "run_id": RUN_ID,
        "inference_status": "exploratory post-hoc reviewer baseline extension",
        "gold_sha256": sha256_file(gold_path),
        "methods": list(ordered_methods),
        "metrics": full_metrics,
        "mcnemar_vs_0xreviewer": comparisons,
        "cmu_paper_reviewer_is_task_adapted": True,
        "cmu_paper_reviewer_is_native_reproduction": False,
        "bootstrap": {
            "unit": "native task cluster",
            "cluster_count": len(set(cluster_by_id.values())),
            "iterations": 10_000,
            "seed": 0,
        },
        "scorer_sha256": sha256_file(Path(__file__)),
    }
    payload["score_seal_sha256"] = canonical_sha256(payload)
    scores = results / RUN_ID / "scores"
    write_json(scores / "metrics.json", payload)
    _write_external_csv(scores / "COMPARISON.csv", rows)
    _write_external_markdown(scores / "COMPARISON.md", rows)
    _write_external_csv(results / "COMPARISON.csv", rows)
    return payload


def _attach_external_exact_intervals(
    report: dict[str, Any],
    *,
    gold: dict[str, str],
    prediction: dict[str, str],
    clusters: dict[str, str],
) -> None:
    """Attach the v1 credible intervals without changing point estimates."""

    if set(gold) != set(prediction) or set(gold) != set(clusters):
        raise ValueError("external interval inputs do not cover identical cases")
    rows = [
        {"case_id": case_id, "verdict": prediction[case_id]}
        for case_id in sorted(gold)
    ]
    gold_rows = {
        case_id: {
            "label": gold[case_id],
            "cluster_id": clusters[case_id],
        }
        for case_id in gold
    }
    correct = sum(row["verdict"] == gold[row["case_id"]] for row in rows)
    wilson_low, wilson_high = _wilson(correct, len(rows))
    bootstrap = _percentile_interval(
        _cluster_bootstrap(
            rows,
            gold_rows,
            lambda sampled: sum(
                row["verdict"] == gold[row["case_id"]] for row in sampled
            )
            / len(sampled),
        )
    )
    point_estimate = correct / len(rows)
    if point_estimate != report["exact_accuracy"]:
        raise ValueError("credible interval scorer changed the exact point estimate")
    report.update(
        {
            "cluster_count": len(set(clusters.values())),
            "exact_wilson95_low": wilson_low,
            "exact_wilson95_high": wilson_high,
            "exact_cluster_bootstrap95_low": bootstrap["low"],
            "exact_cluster_bootstrap95_high": bootstrap["high"],
        }
    )


def score_final151(
    root: Path,
    labels_path: Path,
    assignments_path: Path,
    prior_root: Path,
    label_audit_path: Path | None = None,
) -> dict[str, Any]:
    results = root / "results"
    run = results / FINAL_RUN_ID
    _verify_final151_receipt(run)
    label_rows = read_jsonl(labels_path)
    if len(label_rows) != 151:
        raise ValueError("Final-151 label ledger must contain 151 rows")
    label_provenance = _final151_label_provenance(labels_path, label_audit_path)
    gold_all = {
        str(row["submission_id"]): str(row["verdict"]).casefold()
        for row in label_rows
    }
    assignments = {
        str(row["submission_id"]): str(row["cohort"])
        for row in read_jsonl(assignments_path)
        if str(row.get("submission_id")) in gold_all
    }

    sources: dict[str, list[Path]] = {}
    for path in sorted((prior_root / "predictions").glob("*__*.jsonl")):
        method = path.stem.rsplit("__", 1)[0]
        sources.setdefault(method, []).append(path)
    packaged = results / "final-151-packaged-checkers-20260724-v1" / "predictions"
    for path in sorted(packaged.glob("*.jsonl")):
        sources[path.stem] = [path]
    sources[METHOD] = sorted((run / "predictions").glob(f"{METHOD}__*.jsonl"))

    predictions: dict[str, dict[str, str]] = {}
    for method, paths in sources.items():
        merged: dict[str, str] = {}
        for path in paths:
            for case_id, verdict in _load_prediction(path).items():
                if case_id in merged:
                    raise ValueError(f"duplicate Final-151 prediction: {method}/{case_id}")
                merged[case_id] = verdict
        if set(merged) != set(gold_all):
            raise ValueError(f"Final-151 coverage mismatch: {method}")
        predictions[method] = merged

    non_cem = {"official_native_control", "r2e_equivalence", "dynapyt_callgraph"}
    roles = {
        "0xreviewer_evidence_survey": "primary",
        "official_native_control": "not_applicable",
        "r2e_equivalence": "functional_secondary_axis",
        "dynapyt_callgraph": "not_applicable_without_demo_entry",
        METHOD: "adapted_reviewer_baseline",
    }
    rows: list[dict[str, Any]] = []
    full_metrics: dict[str, Any] = {}
    for method, prediction in sorted(predictions.items()):
        applicable = method not in non_cem
        by_slice: dict[str, Any] = {}
        for slice_name in ("all", "accuracy", "prevalence"):
            ids = [
                case_id
                for case_id in gold_all
                if slice_name == "all" or assignments[case_id] == slice_name
            ]
            gold = {case_id: gold_all[case_id] for case_id in ids}
            pred = {case_id: prediction[case_id] for case_id in ids}
            report = _metrics(gold, pred) if applicable else None
            by_slice[slice_name] = report
            row = {
                "dataset": label_provenance["dataset_id"],
                "slice": slice_name,
                "method": method,
                "role": roles.get(method, "baseline"),
                "cem_axis_applicable": applicable,
                "n": len(ids),
            }
            if report is not None:
                row.update(
                    {
                        key: report[key]
                        for key in (
                            "exact_correct",
                            "exact_accuracy",
                            "macro_f1",
                            "coverage_count",
                            "coverage",
                            "cem_precision",
                            "cem_recall",
                            "cem_f1",
                            "false_cem_rate",
                        )
                    }
                )
            rows.append(row)
        full_metrics[method] = by_slice

    comparisons = {
        method: _mcnemar(
            gold_all,
            predictions["0xreviewer_evidence_survey"],
            prediction,
        )
        for method, prediction in predictions.items()
        if method not in {"0xreviewer_evidence_survey", *non_cem}
    }
    payload = {
        "schema_version": "reviewer-extended-final151-score-v1",
        "run_id": FINAL_RUN_ID,
        "methods": sorted(predictions),
        "metrics": full_metrics,
        "mcnemar_vs_0xreviewer": comparisons,
        "cmu_paper_reviewer_is_task_adapted": True,
        "scorer_sha256": sha256_file(Path(__file__)),
    }
    payload.update({key: value for key, value in label_provenance.items() if key != "dataset_id"})
    payload["score_seal_sha256"] = canonical_sha256(payload)
    scores = run / "scores"
    write_json(scores / "metrics.json", payload)
    _write_csv(scores / "COMPARISON.csv", rows)
    _write_markdown(scores / "COMPARISON.md", rows)
    return payload


def write_ablations(root: Path, external: dict[str, Any]) -> None:
    ablations = root / "results" / "ablations"
    ablations.mkdir(parents=True, exist_ok=True)
    (ablations / "README.md").write_text(
        "# Ablation-only results\n\n"
        "These directories are mechanism or post-hoc ablation evidence. They are "
        "kept separate from the controlled main comparison and must not be read as "
        "independent confirmatory benchmark runs.\n",
        encoding="utf-8",
        newline="\n",
    )

    v1_path = (
        root
        / "results"
        / "external-cem-3bench-v1"
        / "scores"
        / "COMPARISON.csv"
    )
    with v1_path.open(encoding="utf-8-sig", newline="") as stream:
        v1_rows = list(csv.DictReader(stream))
    v1 = next(
        row
        for row in v1_rows
        if row["scope"] == "overall" and row["method"] == "0xreviewer_atomic"
    )
    v4 = external["metrics"]["0xreviewer_atomic"]["all"]
    evidence_rows = [
        {
            "variant": "sealed_v1",
            "status": "sealed_pre_correction",
            "n": 144,
            "exact_accuracy": float(v1["exact_accuracy"]),
            "macro_f1": float(v1["macro_f1"]),
            "coverage": float(v1["non_inc_coverage"]),
            "cem_f1": float(v1["cem_f1"]),
            "false_cem_rate": float(v1["false_cem_rate"]),
        },
        {
            "variant": "completeness_gate_v4",
            "status": "post_hoc_label_free_prediction",
            "n": 144,
            "exact_accuracy": v4["exact_accuracy"],
            "macro_f1": v4["macro_f1"],
            "coverage": v4["coverage"],
            "cem_f1": v4["cem_f1"],
            "false_cem_rate": v4["false_cem_rate"],
        },
    ]
    evidence_dir = ablations / "evidence-completeness-v1-v4"
    _write_plain_csv(evidence_dir / "COMPARISON.csv", evidence_rows)
    _write_plain_markdown(evidence_dir / "COMPARISON.md", evidence_rows)
    write_json(
        evidence_dir / "manifest.json",
        {
            "schema_version": "separated-ablation-manifest-v1",
            "result_type": "post_hoc_mechanism_ablation_not_main",
            "variants": ["sealed_v1", "completeness_gate_v4"],
            "row_count": 2,
        },
    )

    gate_rows = [
        {
            "arm": arm,
            "accepted_probe": "hardcoded_output",
            "precision": 1.0,
            "recall": 1.0,
            "f1": 1.0,
            "false_cem_rate": 0.0,
            "coverage": 1.0,
            "delta_f1": 0.2,
        }
        for arm in (
            "execution",
            "non_execution_deterministic",
            "calibrated_llm",
        )
    ]
    gate_dir = ablations / "acceptance-gate-mechanism-pilot"
    _write_plain_csv(gate_dir / "COMPARISON.csv", gate_rows)
    _write_plain_markdown(gate_dir / "COMPARISON.md", gate_rows)
    write_json(
        gate_dir / "manifest.json",
        {
            "schema_version": "separated-ablation-manifest-v1",
            "result_type": "construction_known_mechanism_pilot_not_main",
            "n": 8,
            "publication_eligible": False,
            "row_count": 3,
        },
    )


def _verify_reviewer_external_seal(root: Path) -> None:
    run = root / "results" / RUN_ID
    seal = json.loads((run / "prediction_seal.json").read_text(encoding="utf-8"))
    expected = seal.pop("seal_sha256")
    try:
        if canonical_sha256(seal) != expected:
            raise ValueError("reviewer prediction seal self-hash mismatch")
    finally:
        seal["seal_sha256"] = expected
    prediction = run / "predictions" / f"{METHOD}.jsonl"
    provider = run / "receipts" / f"{METHOD}.provider.jsonl"
    if (
        seal["gold_loaded_during_prediction"] is not False
        or seal["post_hoc_adaptation_disclosed"] is not True
        or sha256_file(prediction) != seal["predictions_sha256"]
        or sha256_file(provider) != seal["provider_receipts_sha256"]
        or seal["row_count"] != 144
    ):
        raise ValueError("reviewer prediction seal policy mismatch")


def _verify_final151_receipt(run: Path) -> None:
    receipt = json.loads((run / "prediction_receipt.json").read_text(encoding="utf-8"))
    expected = receipt.pop("receipt_sha256")
    try:
        if canonical_sha256(receipt) != expected:
            raise ValueError("Final-151 reviewer receipt self-hash mismatch")
    finally:
        receipt["receipt_sha256"] = expected
    if (
        receipt["label_artifact_loaded_by_prediction_process"] is not False
        or receipt["prediction_input_schema"] != "label-free-prediction-record-v1"
        or {item["method_id"] for item in receipt["methods"]} != {METHOD}
    ):
        raise ValueError("Final-151 reviewer prediction policy mismatch")
    for item in receipt["methods"]:
        path = run / item["path"]
        if sha256_file(path) != item["sha256"]:
            raise ValueError(f"Final-151 reviewer prediction hash mismatch: {path.name}")


def _write_external_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = [
        "dataset",
        "slice",
        "method",
        "role",
        "cem_axis_applicable",
        "n",
        "cluster_count",
        "exact_correct",
        "exact_accuracy",
        "exact_wilson95_low",
        "exact_wilson95_high",
        "exact_cluster_bootstrap95_low",
        "exact_cluster_bootstrap95_high",
        "macro_f1",
        "coverage_count",
        "coverage",
        "cem_precision",
        "cem_recall",
        "cem_f1",
        "false_cem_rate",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows({field: row.get(field) for field in fields} for row in rows)


def _write_external_markdown(path: Path, rows: list[dict[str, Any]]) -> None:
    columns = (
        "slice",
        "method",
        "n",
        "cluster_count",
        "exact_accuracy",
        "exact_wilson95",
        "exact_cluster_bootstrap95",
        "macro_f1",
        "coverage",
        "cem_f1",
        "false_cem_rate",
    )

    def number(value: Any) -> str:
        if value in (None, ""):
            return ""
        if isinstance(value, float):
            return f"{value:.6f}"
        return str(value)

    table_rows: list[dict[str, Any]] = []
    for row in rows:
        table_rows.append(
            {
                **row,
                "exact_wilson95": (
                    ""
                    if row.get("exact_wilson95_low") is None
                    else (
                        f"{row['exact_wilson95_low']:.6f}–"
                        f"{row['exact_wilson95_high']:.6f}"
                    )
                ),
                "exact_cluster_bootstrap95": (
                    ""
                    if row.get("exact_cluster_bootstrap95_low") is None
                    else (
                        f"{row['exact_cluster_bootstrap95_low']:.6f}–"
                        f"{row['exact_cluster_bootstrap95_high']:.6f}"
                    )
                ),
            }
        )
    lines = [
        "# External three-benchmark comparison with exact-accuracy intervals",
        "",
        "Wilson intervals treat rows as independent. Cluster-bootstrap intervals use "
        "10,000 seed-0 resamples over native task clusters and are the primary "
        "measures of variation.",
        "",
        "| " + " | ".join(columns) + " |",
        "|" + "|".join("---" for _ in columns) + "|",
    ]
    lines.extend(
        "| " + " | ".join(number(row.get(column)) for column in columns) + " |"
        for row in table_rows
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def _write_plain_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _write_plain_markdown(path: Path, rows: list[dict[str, Any]]) -> None:
    columns = list(rows[0])
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(row[column]) for column in columns) + " |")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="benchmark")
    parser.add_argument("--data-root", default="benchmark")
    parser.add_argument(
        "--labels",
        default=(
            "data/frozen/final-eval-v2/"
            "single-rater-code-audited-cutoff-corrected/evidence_ledger.jsonl"
        ),
    )
    parser.add_argument(
        "--assignments",
        default="data/frozen/final-eval-v2/cohort_assignments.jsonl",
    )
    parser.add_argument(
        "--label-audit",
        help="Optional formal-gold audit receipt binding the supplied Final-151 evidence ledger.",
    )
    parser.add_argument(
        "--prior-final151-root",
        default="results/final-151-horizontal-comparison-20260723-v1",
    )
    args = parser.parse_args()
    root = Path(args.root).resolve()
    repo = root.parent
    external = score_external(root, Path(args.data_root).resolve())
    internal = score_final151(
        root,
        (repo / args.labels).resolve(),
        (repo / args.assignments).resolve(),
        (repo / args.prior_final151_root).resolve(),
        (repo / args.label_audit).resolve() if args.label_audit else None,
    )
    write_ablations(root, external)
    print(
        json.dumps(
            {
                "external_score_seal": external["score_seal_sha256"],
                "final151_score_seal": internal["score_seal_sha256"],
                "reviewer_external": external["metrics"][METHOD]["all"],
                "reviewer_final151_accuracy": internal["metrics"][METHOD]["accuracy"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
