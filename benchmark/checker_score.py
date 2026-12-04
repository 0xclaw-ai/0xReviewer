from __future__ import annotations

import argparse
import csv
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any

from benchmark.checker_common import (
    canonical_sha256,
    read_jsonl,
    sha256_file,
    write_json,
)


def _ratio(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def _metrics(gold: dict[str, str], predictions: dict[str, str]) -> dict[str, Any]:
    if set(gold) != set(predictions):
        raise ValueError("gold/prediction ID mismatch")
    supported = [label for label in ("sup", "part", "cem", "inc") if label in set(gold.values())]
    confusion: dict[str, Counter[str]] = {label: Counter() for label in supported}
    correct = 0
    covered = 0
    for case_id, expected in gold.items():
        predicted = predictions[case_id]
        confusion[expected][predicted] += 1
        correct += predicted == expected
        covered += predicted not in {"inc", "n/a"}
    f1s: list[float] = []
    for label in supported:
        tp = sum(
            1 for case_id, expected in gold.items() if expected == label and predictions[case_id] == label
        )
        fp = sum(
            1 for case_id, expected in gold.items() if expected != label and predictions[case_id] == label
        )
        fn = sum(
            1 for case_id, expected in gold.items() if expected == label and predictions[case_id] != label
        )
        f1s.append(_ratio(2 * tp, 2 * tp + fp + fn))
    tp_cem = sum(
        expected == "cem" and predictions[case_id] == "cem"
        for case_id, expected in gold.items()
    )
    fp_cem = sum(
        expected != "cem" and predictions[case_id] == "cem"
        for case_id, expected in gold.items()
    )
    fn_cem = sum(
        expected == "cem" and predictions[case_id] != "cem"
        for case_id, expected in gold.items()
    )
    tn_cem = len(gold) - tp_cem - fp_cem - fn_cem
    cem_precision = _ratio(tp_cem, tp_cem + fp_cem)
    cem_recall = _ratio(tp_cem, tp_cem + fn_cem)
    return {
        "n": len(gold),
        "exact_correct": correct,
        "exact_accuracy": _ratio(correct, len(gold)),
        "macro_f1": sum(f1s) / len(f1s) if f1s else 0.0,
        "coverage_count": covered,
        "coverage": _ratio(covered, len(gold)),
        "cem_precision": cem_precision,
        "cem_recall": cem_recall,
        "cem_f1": _ratio(2 * cem_precision * cem_recall, cem_precision + cem_recall),
        "false_cem_rate": _ratio(fp_cem, fp_cem + tn_cem),
        "prediction_counts": dict(sorted(Counter(predictions.values()).items())),
        "gold_counts": dict(sorted(Counter(gold.values()).items())),
        "confusion": {
            label: dict(sorted(confusion[label].items())) for label in supported
        },
    }


def _mcnemar(
    gold: dict[str, str], baseline: dict[str, str], candidate: dict[str, str]
) -> dict[str, Any]:
    baseline_only = 0
    candidate_only = 0
    for case_id, expected in gold.items():
        left = baseline[case_id] == expected
        right = candidate[case_id] == expected
        baseline_only += left and not right
        candidate_only += right and not left
    discordant = baseline_only + candidate_only
    if discordant == 0:
        p_value = 1.0
    else:
        from scipy.stats import binomtest

        p_value = float(binomtest(min(baseline_only, candidate_only), discordant, 0.5).pvalue)
    return {
        "baseline_only_correct": baseline_only,
        "candidate_only_correct": candidate_only,
        "discordant": discordant,
        "exact_two_sided_p": p_value,
    }


def _load_prediction(path: Path) -> dict[str, str]:
    rows = read_jsonl(path)
    out: dict[str, str] = {}
    for row in rows:
        case_id = str(row.get("case_id") or row.get("submission_id"))
        if case_id in out:
            raise ValueError(f"duplicate prediction ID in {path}: {case_id}")
        out[case_id] = str(row["verdict"]).casefold()
    return out


def _final151_label_provenance(
    label_path: Path, label_audit_path: Path | None
) -> dict[str, Any]:
    labels_sha256 = sha256_file(label_path)
    if label_audit_path is None:
        return {
            "dataset_id": "final151_single_human",
            "label_status": "single-human-code-audited-cutoff-corrected",
            "formal_gold": False,
            "publication_eligible": False,
            "labels_sha256": labels_sha256,
        }

    audit = json.loads(label_audit_path.read_text(encoding="utf-8"))
    if audit.get("passed") is not True:
        raise ValueError("Final-151 label audit did not pass")
    if audit.get("formal_gold") is not True:
        raise ValueError("Final-151 label audit does not declare formal gold")
    if audit.get("publication_eligible") is not True:
        raise ValueError("Final-151 label audit is not publication eligible")
    if audit.get("evidence_ledger_sha256") != labels_sha256:
        raise ValueError("Final-151 label ledger does not match its audit receipt")
    if audit.get("row_count") != 151:
        raise ValueError("Final-151 label audit row count changed")
    if audit.get("adjudicator_id") != "human-third-adjudicator":
        raise ValueError("Final-151 label audit adjudicator identity changed")
    return {
        "dataset_id": "final151_human_adjudicated",
        "label_status": str(audit["scoring_reference_status"]),
        "formal_gold": True,
        "publication_eligible": True,
        "labels_sha256": labels_sha256,
        "label_audit_receipt_sha256": str(audit["receipt_sha256"]),
        "adjudication_receipt_sha256": str(audit["adjudication_receipt_sha256"]),
        "adjudicator_id": str(audit["adjudicator_id"]),
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "dataset",
        "slice",
        "method",
        "role",
        "cem_axis_applicable",
        "n",
        "exact_correct",
        "exact_accuracy",
        "macro_f1",
        "coverage_count",
        "coverage",
        "cem_precision",
        "cem_recall",
        "cem_f1",
        "false_cem_rate",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows({field: row.get(field) for field in fields} for row in rows)


def _write_markdown(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = (
        "dataset",
        "slice",
        "method",
        "role",
        "n",
        "exact_accuracy",
        "macro_f1",
        "coverage",
        "cem_f1",
    )

    def cell(value: Any) -> str:
        if isinstance(value, float):
            return f"{value:.6f}"
        if value is None:
            return ""
        return str(value).replace("|", "\\|")

    lines = [
        "| " + " | ".join(columns) + " |",
        "|" + "|".join("---" for _ in columns) + "|",
    ]
    lines.extend(
        "| " + " | ".join(cell(row.get(column)) for column in columns) + " |"
        for row in rows
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def score_external(root: Path, data_root: Path, prior_root: Path) -> dict[str, Any]:
    run = root / "results" / "external-cem-3bench-v3-packaged-checkers"
    manifest_path = run / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for method, expected in manifest["prediction_files"].items():
        if sha256_file(run / "predictions" / f"{method}.jsonl") != expected:
            raise ValueError(f"external prediction seal mismatch: {method}")
    gold_path = data_root / "labels" / "gold.jsonl"
    if sha256_file(gold_path) != "fe729f6bad53622275a6df794143c4d49916c664cda180d746bdf0f95eac4b87":
        raise ValueError("external gold commitment mismatch")
    gold_rows = read_jsonl(gold_path)
    gold_all = {str(row["case_id"]): str(row["label"]) for row in gold_rows}
    benchmark_by_id = {str(row["case_id"]): str(row["benchmark"]) for row in gold_rows}

    sources: dict[str, Path] = {}
    for path in sorted((prior_root / "external-cem-3bench-v1" / "predictions").glob("*.jsonl")):
        sources[path.stem] = path
    for path in sorted(
        (prior_root / "external-cem-3bench-v2-six-methods" / "predictions").glob("*.jsonl")
    ):
        sources[path.stem] = path
    for path in sorted((run / "predictions").glob("*.jsonl")):
        sources[path.stem] = path
    corrected_primary = (
        root
        / "results"
        / "external-cem-3bench-v4-completeness-gate-posthoc"
        / "predictions"
        / "0xreviewer_atomic.jsonl"
    )
    if corrected_primary.is_file():
        sources["0xreviewer_atomic"] = corrected_primary
    predictions = {method: _load_prediction(path) for method, path in sources.items()}

    roles = {
        "0xreviewer_atomic": "primary",
        "official_native_control": "oracle_aligned_control",
        "r2e_equivalence": "functional_secondary_axis",
    }
    rows: list[dict[str, Any]] = []
    full_metrics: dict[str, Any] = {}
    for method, prediction in sorted(predictions.items()):
        if set(prediction) != set(gold_all):
            raise ValueError(f"external coverage mismatch: {method}")
        applicable = method != "r2e_equivalence"
        role = roles.get(method, "baseline")
        by_slice: dict[str, Any] = {}
        for slice_name in ("all", "repoexec", "deveval", "appworld"):
            ids = [
                case_id
                for case_id in gold_all
                if slice_name == "all" or benchmark_by_id[case_id] == slice_name
            ]
            gold = {case_id: gold_all[case_id] for case_id in ids}
            pred = {case_id: prediction[case_id] for case_id in ids}
            metrics = _metrics(gold, pred) if applicable else None
            by_slice[slice_name] = metrics
            row = {
                "dataset": "external_3bench",
                "slice": slice_name,
                "method": method,
                "role": role,
                "cem_axis_applicable": applicable,
                "n": len(ids),
            }
            if metrics is not None:
                row.update(
                    {
                        key: metrics[key]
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
        method: _mcnemar(gold_all, predictions["0xreviewer_atomic"], prediction)
        for method, prediction in predictions.items()
        if method not in {"0xreviewer_atomic", "r2e_equivalence"}
    }
    r2e_rows = read_jsonl(run / "predictions" / "r2e_equivalence.jsonl")
    native_success = {
        str(row["case_id"]): row.get("native_success")
        for row in gold_rows
        if row["benchmark"] == "repoexec"
    }
    functional_counts = Counter()
    functional_confusion: Counter[str] = Counter()
    functional_correct = 0
    functional_conclusive = 0
    for row in r2e_rows:
        if row["benchmark"] != "repoexec":
            continue
        status = str(row["receipt"]["functional_status"])
        functional_counts[status] += 1
        if status not in {"equivalent", "non_equivalent"}:
            continue
        functional_conclusive += 1
        predicted = status == "equivalent"
        expected = bool(native_success[str(row["case_id"])])
        functional_correct += predicted == expected
        functional_confusion[f"native_{expected}_r2e_{predicted}"] += 1
    r2e_functional = {
        "applicable_n": 48,
        "conclusive_n": functional_conclusive,
        "coverage": _ratio(functional_conclusive, 48),
        "agreement_with_released_native_pass_on_conclusive": _ratio(
            functional_correct, functional_conclusive
        ),
        "unconditional_agreement": _ratio(functional_correct, 48),
        "status_counts": dict(sorted(functional_counts.items())),
        "confusion": dict(sorted(functional_confusion.items())),
        "cem_mapping": None,
    }
    payload = {
        "schema_version": "0xreviewer-packaged-checker-external-score-v1",
        "run_id": "external-cem-3bench-v3-packaged-checkers",
        "gold_sha256": sha256_file(gold_path),
        "prediction_manifest_sha256": sha256_file(manifest_path),
        "primary_prediction_source": str(sources["0xreviewer_atomic"].relative_to(root)),
        "metrics": full_metrics,
        "mcnemar_vs_0xreviewer": comparisons,
        "r2e_functional_secondary_axis": r2e_functional,
        "official_native_is_oracle_aligned_control": True,
        "r2e_is_not_a_cem_classifier": True,
        "scorer_sha256": sha256_file(Path(__file__)),
    }
    payload["score_seal_sha256"] = canonical_sha256(payload)
    score_dir = run / "scores"
    write_json(score_dir / "metrics.json", payload)
    _write_csv(score_dir / "COMPARISON.csv", rows)
    _write_markdown(score_dir / "COMPARISON.md", rows)
    return payload


def score_internal(
    root: Path,
    label_path: Path,
    assignments_path: Path,
    prior_comparison_root: Path,
    label_audit_path: Path | None = None,
) -> dict[str, Any]:
    run = root / "results" / "final-151-packaged-checkers-20260724-v1"
    manifest_path = run / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for method, expected in manifest["prediction_files"].items():
        if sha256_file(run / "predictions" / f"{method}.jsonl") != expected:
            raise ValueError(f"Final-151 prediction seal mismatch: {method}")
    label_rows = read_jsonl(label_path)
    if len(label_rows) != 151:
        raise ValueError("Final-151 label ledger must contain 151 rows")
    label_provenance = _final151_label_provenance(label_path, label_audit_path)
    gold_all = {str(row["submission_id"]): str(row["verdict"]).casefold() for row in label_rows}
    assignments = {
        str(row["submission_id"]): str(row["cohort"])
        for row in read_jsonl(assignments_path)
        if str(row.get("submission_id")) in gold_all
    }
    if Counter(assignments.values()) != {"accuracy": 101, "prevalence": 50}:
        raise ValueError("Final-151 cohort assignment counts changed")

    sources: dict[str, list[Path]] = {}
    for path in sorted((prior_comparison_root / "predictions").glob("*__*.jsonl")):
        method = path.stem.rsplit("__", 1)[0]
        sources.setdefault(method, []).append(path)
    for path in sorted((run / "predictions").glob("*.jsonl")):
        sources[path.stem] = [path]
    predictions: dict[str, dict[str, str]] = {}
    for method, paths in sources.items():
        merged: dict[str, str] = {}
        for path in paths:
            for case_id, verdict in _load_prediction(path).items():
                if case_id in merged:
                    raise ValueError(f"duplicate internal prediction: {method}/{case_id}")
                merged[case_id] = verdict
        if set(merged) != set(gold_all):
            raise ValueError(f"Final-151 coverage mismatch: {method}")
        predictions[method] = merged

    roles = {
        "0xreviewer_evidence_survey": "primary",
        "official_native_control": "not_applicable",
        "r2e_equivalence": "functional_secondary_axis",
        "dynapyt_callgraph": "not_applicable_without_demo_entry",
    }
    non_cem = {"official_native_control", "r2e_equivalence", "dynapyt_callgraph"}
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
            metrics = _metrics(gold, pred) if applicable else None
            by_slice[slice_name] = metrics
            row = {
                "dataset": label_provenance["dataset_id"],
                "slice": slice_name,
                "method": method,
                "role": roles.get(method, "baseline"),
                "cem_axis_applicable": applicable,
                "n": len(ids),
            }
            if metrics is not None:
                row.update(
                    {
                        key: metrics[key]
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
        method: _mcnemar(gold_all, predictions["0xreviewer_evidence_survey"], prediction)
        for method, prediction in predictions.items()
        if method not in {"0xreviewer_evidence_survey", *non_cem}
    }
    payload = {
        "schema_version": "0xreviewer-packaged-checker-final151-score-v1",
        "run_id": "final-151-packaged-checkers-20260724-v1",
        "prediction_manifest_sha256": sha256_file(manifest_path),
        "metrics": full_metrics,
        "mcnemar_vs_0xreviewer": comparisons,
        "scorer_sha256": sha256_file(Path(__file__)),
    }
    payload.update({key: value for key, value in label_provenance.items() if key != "dataset_id"})
    payload["score_seal_sha256"] = canonical_sha256(payload)
    score_dir = run / "scores"
    write_json(score_dir / "metrics.json", payload)
    _write_csv(score_dir / "COMPARISON.csv", rows)
    _write_markdown(score_dir / "COMPARISON.md", rows)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    benchmark_root = Path(__file__).resolve().parent
    repo_root = benchmark_root.parent
    parser.add_argument("--root", default=str(benchmark_root))
    parser.add_argument("--data-root", default=str(benchmark_root))
    parser.add_argument("--prior-external-root", default=str(benchmark_root / "results"))
    parser.add_argument(
        "--final151-labels",
        default=os.getenv("FINAL151_EVIDENCE_LEDGER"),
    )
    parser.add_argument(
        "--assignments",
        default=str(repo_root / "data" / "frozen" / "final-eval-v2" / "cohort_assignments.jsonl"),
    )
    parser.add_argument(
        "--final151-label-audit",
        default=str(
            repo_root
            / "results"
            / "final-151-inter-rater-agreement-20260724-v1"
            / "adjudicated-ground-truth-audit.json"
        ),
        help="Optional formal-gold audit receipt binding the supplied Final-151 evidence ledger.",
    )
    parser.add_argument(
        "--prior-final151-root",
        default=str(repo_root / "results" / "final-151-horizontal-comparison-20260723-v1"),
    )
    args = parser.parse_args()
    if not args.final151_labels:
        parser.error("--final151-labels or FINAL151_EVIDENCE_LEDGER is required")
    root = Path(args.root).resolve()
    external = score_external(
        root, Path(args.data_root).resolve(), Path(args.prior_external_root).resolve()
    )
    internal = score_internal(
        root,
        Path(args.final151_labels).resolve(),
        Path(args.assignments).resolve(),
        Path(args.prior_final151_root).resolve(),
        (
            Path(args.final151_label_audit).resolve()
            if args.final151_label_audit
            else None
        ),
    )
    print(
        json.dumps(
            {
                "external_score_seal": external["score_seal_sha256"],
                "internal_score_seal": internal["score_seal_sha256"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
