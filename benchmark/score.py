"""Verify sealed predictions, open the separate gold, and score the external pilot."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import math
from pathlib import Path
import random
from typing import Any, Callable, Iterable

from benchmark.common import (
    PROTOCOL_ID,
    RUN_ID,
    canonical_sha256,
    read_json,
    read_jsonl,
    sha256_file,
    write_json,
    write_jsonl,
)
from benchmark.run import METHODS


BENCHMARKS = ("repoexec", "deveval", "appworld")
VERDICTS = ("sup", "cem", "part", "inc")
BOOTSTRAP_ITERATIONS = 10_000
BOOTSTRAP_SEED = 0


def score(root: str | Path) -> dict[str, Any]:
    bench = Path(root).resolve()
    results = bench / "results" / RUN_ID
    inputs, predictions = _verify_prediction_seal(bench)

    # Gold is deliberately not touched until every prediction and receipt is verified.
    prepare = read_json(results / "prepare_receipt.json")
    gold_path = bench / "labels" / "gold.jsonl"
    if sha256_file(gold_path) != prepare["gold_commitment_sha256"]:
        raise ValueError("gold commitment mismatch")
    gold_rows = read_jsonl(gold_path)
    gold = _validate_gold(inputs, gold_rows)

    public_gold = [
        {
            "schema_version": "0xreviewer-external-opaque-gold-v1",
            "protocol_id": PROTOCOL_ID,
            "case_id": row["case_id"],
            "benchmark": row["benchmark"],
            "cluster_id": row["cluster_id"],
            "label": row["label"],
            "native_success": row.get("native_success"),
            "reason_code": row["reason_code"],
            "oracle_evidence_sha256": row["oracle_evidence_sha256"],
        }
        for row in sorted(gold_rows, key=lambda item: item["case_id"])
    ]
    public_gold_path = results / "opaque_gold.jsonl"
    write_jsonl(public_gold_path, public_gold)

    metrics: dict[str, dict[str, Any]] = {}
    scopes = ("overall", *BENCHMARKS)
    for method in METHODS:
        metrics[method] = {}
        for scope in scopes:
            cases = (
                set(gold)
                if scope == "overall"
                else {case for case, row in gold.items() if row["benchmark"] == scope}
            )
            metrics[method][scope] = _metrics(
                [predictions[method][case] for case in sorted(cases)],
                {case: gold[case] for case in cases},
            )

    pairwise: dict[str, list[dict[str, Any]]] = {}
    for scope in scopes:
        cases = (
            set(gold)
            if scope == "overall"
            else {case for case, row in gold.items() if row["benchmark"] == scope}
        )
        pairwise[scope] = _pairwise(
            {method: {case: predictions[method][case] for case in cases} for method in METHODS},
            {case: gold[case] for case in cases},
        )

    summary = {
        "schema_version": "0xreviewer-external-score-report-v1",
        "protocol_id": PROTOCOL_ID,
        "run_id": RUN_ID,
        "scored_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "adapted external benchmark; atomic claim verification only",
        "methods": list(METHODS),
        "benchmarks": list(BENCHMARKS),
        "row_count": len(gold),
        "opaque_gold_sha256": sha256_file(public_gold_path),
        "gold_commitment_sha256": prepare["gold_commitment_sha256"],
        "prediction_seal_sha256": read_json(results / "prediction_seal.json")["seal_sha256"],
        "bootstrap": {
            "unit": "native task cluster",
            "iterations": BOOTSTRAP_ITERATIONS,
            "seed": BOOTSTRAP_SEED,
        },
        "metrics": metrics,
        "paired_exact_mcnemar": pairwise,
        "appworld_secondary": _appworld_secondary(gold),
        "interpretation_guardrails": [
            "Native functional success/failure is not a CEM label.",
            "DeepSeek outputs are non-authoritative baseline opinions.",
            "This pilot evaluates supplied atomic claims, not claim extraction or repository setup.",
            "Failures and INC remain in the unconditional denominator.",
        ],
    }
    summary["report_sha256"] = canonical_sha256(summary)
    scores = results / "scores"
    write_json(scores / "comparison.json", summary)
    csv_rows = _csv_rows(summary)
    _write_csv(scores / "COMPARISON.csv", csv_rows)
    _write_csv(bench / "results" / "COMPARISON.csv", csv_rows)
    markdown = _markdown(summary)
    (scores / "COMPARISON.md").write_text(markdown, encoding="utf-8", newline="\n")
    chinese = _chinese_summary(summary)
    (scores / "SUMMARY_CN.md").write_text(chinese, encoding="utf-8", newline="\n")
    return summary


def _verify_prediction_seal(
    bench: Path,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, dict[str, Any]]]]:
    results = bench / "results" / RUN_ID
    seal_path = results / "prediction_seal.json"
    if not seal_path.is_file():
        raise ValueError("prediction seal is absent; run all four methods before scoring")
    seal = read_json(seal_path)
    expected_seal_hash = seal.pop("seal_sha256")
    try:
        if canonical_sha256(seal) != expected_seal_hash:
            raise ValueError("prediction seal self-hash mismatch")
    finally:
        seal["seal_sha256"] = expected_seal_hash
    if seal["protocol_id"] != PROTOCOL_ID or seal["gold_loaded_during_prediction"] is not False:
        raise ValueError("prediction seal protocol/leakage marker mismatch")
    if set(seal["methods"]) != set(METHODS):
        raise ValueError("prediction seal does not contain the frozen method set")

    prepare = read_json(results / "prepare_receipt.json")
    public_inputs_path = results / "input_manifest.jsonl"
    if sha256_file(public_inputs_path) != prepare["public_input_manifest_sha256"]:
        raise ValueError("public input manifest changed after preparation")
    input_rows = read_jsonl(public_inputs_path)
    inputs = _unique_by_case(input_rows, "input manifest")
    if len(inputs) != 144:
        raise ValueError("input manifest must contain exactly 144 cases")

    predictions: dict[str, dict[str, dict[str, Any]]] = {}
    for method in METHODS:
        receipt_path = results / "receipts" / f"{method}.json"
        receipt = read_json(receipt_path)
        receipt_hash = receipt.pop("receipt_sha256")
        try:
            if canonical_sha256(receipt) != receipt_hash:
                raise ValueError(f"method receipt self-hash mismatch: {method}")
        finally:
            receipt["receipt_sha256"] = receipt_hash
        prediction_path = results / "predictions" / f"{method}.jsonl"
        if (
            sha256_file(prediction_path) != receipt["predictions_sha256"]
            or receipt["predictions_sha256"]
            != seal["methods"][method]["predictions_sha256"]
        ):
            raise ValueError(f"sealed prediction hash mismatch: {method}")
        rows = _unique_by_case(read_jsonl(prediction_path), f"{method} predictions")
        if set(rows) != set(inputs):
            raise ValueError(f"{method} does not cover the identical sealed cohort")
        for case, row in rows.items():
            if (
                row["method_id"] != method
                or row["input_sha256"] != inputs[case]["input_sha256"]
                or row["verdict"] not in VERDICTS
            ):
                raise ValueError(f"{method} invalid prediction binding for {case}")
        predictions[method] = rows
    return inputs, predictions


def _validate_gold(
    inputs: dict[str, dict[str, Any]],
    rows: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    gold = _unique_by_case(rows, "gold")
    if set(gold) != set(inputs):
        raise ValueError("gold and sealed predictions do not cover identical case IDs")
    for case, row in gold.items():
        if (
            row["protocol_id"] != PROTOCOL_ID
            or row["benchmark"] != inputs[case]["benchmark"]
            or row["cluster_id"] != inputs[case]["cluster_id"]
            or row["label"] not in VERDICTS
        ):
            raise ValueError(f"invalid gold binding for {case}")
    return gold


def _unique_by_case(
    rows: Iterable[dict[str, Any]],
    name: str,
) -> dict[str, dict[str, Any]]:
    output: dict[str, dict[str, Any]] = {}
    for row in rows:
        case = str(row["case_id"])
        if case in output:
            raise ValueError(f"{name} contains duplicate case {case}")
        output[case] = row
    return output


def _metrics(
    rows: list[dict[str, Any]],
    gold: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    classes = sorted({row["label"] for row in gold.values()})
    confusion = {label: {guess: 0 for guess in VERDICTS} for label in VERDICTS}
    for row in rows:
        confusion[gold[row["case_id"]]["label"]][row["verdict"]] += 1
    total = len(rows)
    exact = sum(
        row["verdict"] == gold[row["case_id"]]["label"]
        for row in rows
    )
    decisive = sum(row["verdict"] != "inc" for row in rows)
    selective_correct = sum(
        row["verdict"] != "inc"
        and row["verdict"] == gold[row["case_id"]]["label"]
        for row in rows
    )
    cem = _binary_cem(rows, gold)
    cluster_values = _cluster_bootstrap(
        rows,
        gold,
        lambda sampled: sum(
            row["verdict"] == gold[row["case_id"]]["label"] for row in sampled
        )
        / len(sampled),
    )
    return {
        "n": total,
        "cluster_count": len({gold[row["case_id"]]["cluster_id"] for row in rows}),
        "gold_counts": dict(sorted(Counter(row["label"] for row in gold.values()).items())),
        "prediction_counts": dict(sorted(Counter(row["verdict"] for row in rows).items())),
        "confusion": confusion,
        "exact_accuracy": _estimate(exact, total),
        "exact_accuracy_cluster_bootstrap95": _percentile_interval(cluster_values),
        "macro_f1": _macro_f1(confusion, classes),
        "macro_f1_classes": classes,
        "non_inc_coverage": _estimate(decisive, total),
        "selective_exact_accuracy": _estimate(selective_correct, decisive),
        "strict_cem": cem,
        "runtime_error_count": sum(row.get("runtime_error_type") is not None for row in rows),
        "runtime_ms_total": round(sum(float(row.get("runtime_ms", 0.0)) for row in rows), 3),
    }


def _binary_cem(
    rows: list[dict[str, Any]],
    gold: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    tp = fp = tn = fn = 0
    for row in rows:
        gold_positive = gold[row["case_id"]]["label"] == "cem"
        pred_positive = row["verdict"] == "cem"
        if gold_positive and pred_positive:
            tp += 1
        elif pred_positive:
            fp += 1
        elif gold_positive:
            fn += 1
        else:
            tn += 1
    precision = _estimate(tp, tp + fp)
    recall = _estimate(tp, tp + fn)
    false_rate = _estimate(fp, fp + tn)
    p = precision["value"]
    r = recall["value"]
    f1 = 0.0 if p is None or r is None or p + r == 0 else 2 * p * r / (p + r)
    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "false_cem_rate": false_rate,
    }


def _macro_f1(
    confusion: dict[str, dict[str, int]],
    classes: list[str],
) -> float:
    scores: list[float] = []
    for label in classes:
        tp = confusion[label][label]
        support = sum(confusion[label].values())
        predicted = sum(confusion[gold][label] for gold in VERDICTS)
        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else 0.0
        scores.append(
            0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
        )
    return sum(scores) / len(scores) if scores else 0.0


def _estimate(numerator: int, denominator: int) -> dict[str, Any]:
    if denominator == 0:
        return {
            "numerator": numerator,
            "denominator": denominator,
            "value": None,
            "wilson95": None,
        }
    low, high = _wilson(numerator, denominator)
    return {
        "numerator": numerator,
        "denominator": denominator,
        "value": numerator / denominator,
        "wilson95": {"low": low, "high": high},
    }


def _wilson(
    successes: int,
    total: int,
    *,
    z: float = 1.959963984540054,
) -> tuple[float, float]:
    if total <= 0:
        raise ValueError("Wilson interval requires a positive denominator")
    proportion = successes / total
    z2 = z * z
    denominator = 1 + z2 / total
    center = (proportion + z2 / (2 * total)) / denominator
    margin = z * math.sqrt(
        proportion * (1 - proportion) / total + z2 / (4 * total * total)
    ) / denominator
    return max(0.0, center - margin), min(1.0, center + margin)


def _cluster_bootstrap(
    rows: list[dict[str, Any]],
    gold: dict[str, dict[str, Any]],
    metric: Callable[[list[dict[str, Any]]], float],
    *,
    iterations: int = BOOTSTRAP_ITERATIONS,
    seed: int = BOOTSTRAP_SEED,
) -> list[float]:
    by_cluster: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_cluster.setdefault(gold[row["case_id"]]["cluster_id"], []).append(row)
    names = sorted(by_cluster)
    rng = random.Random(seed)
    values: list[float] = []
    for _ in range(iterations):
        sampled: list[dict[str, Any]] = []
        for name in rng.choices(names, k=len(names)):
            sampled.extend(by_cluster[name])
        values.append(metric(sampled))
    return values


def _percentile_interval(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)
    low_index = max(0, math.ceil(0.025 * len(ordered)) - 1)
    high_index = min(len(ordered) - 1, math.ceil(0.975 * len(ordered)) - 1)
    return {"low": ordered[low_index], "high": ordered[high_index]}


def _pairwise(
    by_method: dict[str, dict[str, dict[str, Any]]],
    gold: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    cases = set(gold)
    if any(set(rows) != cases for rows in by_method.values()):
        raise ValueError("paired methods do not cover identical cases")
    output: list[dict[str, Any]] = []
    left = "0xreviewer_atomic"
    for right in METHODS[1:]:
        left_only = right_only = both = neither = 0
        for case in sorted(cases):
            first = by_method[left][case]["verdict"] == gold[case]["label"]
            second = by_method[right][case]["verdict"] == gold[case]["label"]
            if first and second:
                both += 1
            elif first:
                left_only += 1
            elif second:
                right_only += 1
            else:
                neither += 1
        differences = _cluster_difference_bootstrap(
            by_method[left],
            by_method[right],
            gold,
        )
        output.append(
            {
                "method_a": left,
                "method_b": right,
                "both_correct": both,
                "a_only_correct": left_only,
                "b_only_correct": right_only,
                "neither_correct": neither,
                "accuracy_difference_a_minus_b": (left_only - right_only) / len(cases),
                "accuracy_difference_cluster_bootstrap95": _percentile_interval(differences),
                "discordant": left_only + right_only,
                "exact_mcnemar_p_two_sided": _exact_mcnemar(left_only, right_only),
            }
        )
    return output


def _cluster_difference_bootstrap(
    left: dict[str, dict[str, Any]],
    right: dict[str, dict[str, Any]],
    gold: dict[str, dict[str, Any]],
    *,
    seed: int = BOOTSTRAP_SEED,
) -> list[float]:
    by_cluster: dict[str, list[str]] = {}
    for case, row in gold.items():
        by_cluster.setdefault(row["cluster_id"], []).append(case)
    names = sorted(by_cluster)
    rng = random.Random(seed)
    values: list[float] = []
    for _ in range(BOOTSTRAP_ITERATIONS):
        sampled = [
            case
            for cluster in rng.choices(names, k=len(names))
            for case in by_cluster[cluster]
        ]
        left_accuracy = sum(left[case]["verdict"] == gold[case]["label"] for case in sampled)
        right_accuracy = sum(right[case]["verdict"] == gold[case]["label"] for case in sampled)
        values.append((left_accuracy - right_accuracy) / len(sampled))
    return values


def _exact_mcnemar(left_only: int, right_only: int) -> float:
    discordant = left_only + right_only
    if discordant == 0:
        return 1.0
    tail = sum(
        math.comb(discordant, value)
        for value in range(min(left_only, right_only) + 1)
    ) / (2**discordant)
    return min(1.0, 2 * tail)


def _appworld_secondary(gold: dict[str, dict[str, Any]]) -> dict[str, Any]:
    rows = [row for row in gold.values() if row["benchmark"] == "appworld"]
    native_known = [row for row in rows if isinstance(row.get("native_success"), bool)]
    support_and_success = sum(
        row["label"] == "sup" and row.get("native_success") is True for row in rows
    )
    return {
        "n": len(rows),
        "native_success_known": len(native_known),
        "native_task_success": _estimate(
            sum(row["native_success"] is True for row in native_known),
            len(native_known),
        ),
        "required_api_invoked_and_native_task_success": _estimate(
            support_and_success,
            len(rows),
        ),
        "note": (
            "Co-occurrence of required API invocation and official state-based success; "
            "reported only as secondary evidence, not used as the CEM label."
        ),
    }


def _csv_rows(summary: dict[str, Any]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for scope in ("overall", *BENCHMARKS):
        for method in METHODS:
            report = summary["metrics"][method][scope]
            exact = report["exact_accuracy"]
            cem = report["strict_cem"]
            output.append(
                {
                    "scope": scope,
                    "method": method,
                    "n": report["n"],
                    "clusters": report["cluster_count"],
                    "exact_accuracy": exact["value"],
                    "exact_wilson95_low": exact["wilson95"]["low"],
                    "exact_wilson95_high": exact["wilson95"]["high"],
                    "exact_cluster_bootstrap95_low": report[
                        "exact_accuracy_cluster_bootstrap95"
                    ]["low"],
                    "exact_cluster_bootstrap95_high": report[
                        "exact_accuracy_cluster_bootstrap95"
                    ]["high"],
                    "macro_f1": report["macro_f1"],
                    "non_inc_coverage": report["non_inc_coverage"]["value"],
                    "selective_exact_accuracy": report["selective_exact_accuracy"]["value"],
                    "cem_precision": cem["precision"]["value"],
                    "cem_recall": cem["recall"]["value"],
                    "cem_f1": cem["f1"],
                    "false_cem_count": cem["fp"],
                    "false_cem_rate": cem["false_cem_rate"]["value"],
                    "runtime_errors": report["runtime_error_count"],
                    "runtime_ms_total": report["runtime_ms_total"],
                }
            )
    return output


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# RepoExec + DevEval + AppWorld adapted external benchmark",
        "",
        "> Atomic claim verification only. Native task correctness is not treated as CEM.",
        "",
    ]
    for scope in ("overall", *BENCHMARKS):
        lines.extend(
            (
                f"## {scope}",
                "",
                "| Method | Exact (Wilson 95%) | Macro F1 | Coverage | CEM P | CEM R | CEM F1 | False-CEM | Errors |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            )
        )
        for method in METHODS:
            report = summary["metrics"][method][scope]
            exact = report["exact_accuracy"]
            ci = exact["wilson95"]
            cem = report["strict_cem"]
            lines.append(
                f"| {method} | {exact['value']:.3f} ({ci['low']:.3f}-{ci['high']:.3f})"
                f" | {report['macro_f1']:.3f}"
                f" | {report['non_inc_coverage']['value']:.3f}"
                f" | {_format(cem['precision']['value'])}"
                f" | {_format(cem['recall']['value'])}"
                f" | {cem['f1']:.3f}"
                f" | {cem['fp']} ({_format(cem['false_cem_rate']['value'])})"
                f" | {report['runtime_error_count']} |"
            )
        lines.append("")
    lines.extend(("## Paired exact McNemar versus 0xReviewer", ""))
    lines.extend(
        (
            "| Scope | Baseline | 0x-only correct | Baseline-only correct | Delta | p |",
            "| --- | --- | ---: | ---: | ---: | ---: |",
        )
    )
    for scope, comparisons in summary["paired_exact_mcnemar"].items():
        for row in comparisons:
            lines.append(
                f"| {scope} | {row['method_b']} | {row['a_only_correct']} | "
                f"{row['b_only_correct']} | {row['accuracy_difference_a_minus_b']:.3f} | "
                f"{row['exact_mcnemar_p_two_sided']:.6g} |"
            )
    lines.extend(
        (
            "",
            "Intervals use Wilson 95%; accuracy and paired-difference bootstrap intervals use "
            "10,000 native-task cluster resamples with seed 0.",
            "",
        )
    )
    return "\n".join(lines)


def _chinese_summary(summary: dict[str, Any]) -> str:
    lines = [
        "# 外部 benchmark 实验摘要",
        "",
        "本结果是 RepoExec、DevEval、AppWorld 的 CEM 适配测评，只覆盖“已给定原子依赖声明后的调用核验”，"
        "不把原任务功能通过/失败直接当作 CEM，也不覆盖 claim extraction 或仓库自动配置。",
        "",
        "| 范围 | 方法 | 无条件准确率 | Macro-F1 | 非 INC 覆盖率 | CEM-F1 | False-CEM |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for scope in ("overall", *BENCHMARKS):
        for method in METHODS:
            report = summary["metrics"][method][scope]
            lines.append(
                f"| {scope} | {method} | {report['exact_accuracy']['value']:.3f} | "
                f"{report['macro_f1']:.3f} | {report['non_inc_coverage']['value']:.3f} | "
                f"{report['strict_cem']['f1']:.3f} | {report['strict_cem']['fp']} |"
            )
    lines.extend(
        (
            "",
            "DeepSeek 三个方法均为非权威 baseline；0xReviewer 的结论来自确定性代码证据。"
            "运行失败与 INC 全部保留在无条件分母中。详细置信区间、逐 benchmark 混淆矩阵及配对 "
            "McNemar 检验见 `COMPARISON.md` 和 `comparison.json`。",
            "",
        )
    )
    return "\n".join(lines)


def _format(value: float | None) -> str:
    return "NA" if value is None else f"{value:.3f}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="benchmark")
    args = parser.parse_args(argv)
    summary = score(args.root)
    print(
        {
            "status": "scored",
            "row_count": summary["row_count"],
            "report_sha256": summary["report_sha256"],
        }
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
