"""Score the six-method post-hoc external-baseline extension."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import platform
from pathlib import Path
import sys
from typing import Any

from benchmark.audit import _git, _package_version
from benchmark.common import (
    PROTOCOL_ID,
    canonical_sha256,
    read_json,
    read_jsonl,
    sha256_file,
    write_json,
)
from benchmark.external_run import (
    ADDENDUM_ID,
    EXTERNAL_METHODS,
    EXTERNAL_RUN_ID,
    _verify_addendum,
)
from benchmark.run import METHODS as CORE_METHODS
from benchmark.score import (
    BENCHMARKS,
    VERDICTS,
    _appworld_secondary,
    _cluster_difference_bootstrap,
    _exact_mcnemar,
    _format,
    _metrics,
    _percentile_interval,
    _unique_by_case,
    _verify_prediction_seal,
    _write_csv,
)


COMBINED_METHODS = (*CORE_METHODS, *EXTERNAL_METHODS)
DISPLAY_NAMES = {
    "0xreviewer_atomic": "0xReviewer",
    "deepseek_text_only": "DeepSeek text-only",
    "deepseek_metadata": "DeepSeek metadata",
    "deepseek_readonly_agent": "DeepSeek read-only agent",
    "agent_as_a_judge_full_repository": "Agent-as-a-Judge",
    "codevisionary_full_repository": "CodeVisionary",
}


def score_external_extension(root: str | Path) -> dict[str, Any]:
    bench = Path(root).resolve()
    addendum = _verify_addendum(bench)
    inputs, parent_predictions = _verify_prediction_seal(bench)
    external_predictions = _verify_external_seal(bench, inputs)
    predictions = {**parent_predictions, **external_predictions}
    if set(predictions) != set(COMBINED_METHODS):
        raise ValueError("combined method set does not match the frozen extension")

    # Gold is loaded only after both the parent and external prediction seals validate.
    parent_results = bench / "results" / addendum["parent"]["run_id"]
    gold_path = bench / "labels" / "gold.jsonl"
    if sha256_file(gold_path) != addendum["parent"]["gold_commitment_sha256"]:
        raise ValueError("gold commitment changed after the addendum freeze")
    gold_rows = read_jsonl(gold_path)
    gold = _unique_by_case(gold_rows, "gold")
    if set(gold) != set(inputs):
        raise ValueError("gold does not cover the identical six-method cohort")
    for case, row in gold.items():
        if (
            row["protocol_id"] != PROTOCOL_ID
            or row["benchmark"] != inputs[case]["benchmark"]
            or row["cluster_id"] != inputs[case]["cluster_id"]
            or row["label"] not in VERDICTS
        ):
            raise ValueError(f"invalid gold binding for {case}")

    scopes = ("overall", *BENCHMARKS)
    metrics: dict[str, dict[str, Any]] = {}
    for method in COMBINED_METHODS:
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

    pairwise = {
        scope: _pairwise_vs_0x(
            {
                method: {
                    case: predictions[method][case]
                    for case, row in gold.items()
                    if scope == "overall" or row["benchmark"] == scope
                }
                for method in COMBINED_METHODS
            },
            {
                case: row
                for case, row in gold.items()
                if scope == "overall" or row["benchmark"] == scope
            },
        )
        for scope in scopes
    }
    accounting = _provider_accounting(bench, addendum)
    summary = {
        "schema_version": "0xreviewer-external-six-method-score-report-v1",
        "addendum_id": ADDENDUM_ID,
        "protocol_id": PROTOCOL_ID,
        "run_id": EXTERNAL_RUN_ID,
        "parent_run_id": addendum["parent"]["run_id"],
        "scored_at_utc": datetime.now(timezone.utc).isoformat(),
        "inference_status": "exploratory post-hoc baseline extension",
        "scope": "adapted external benchmark; atomic claim verification only",
        "gold_was_revealed_before_addendum": True,
        "external_methods_preexisted_this_benchmark": True,
        "methods": list(COMBINED_METHODS),
        "method_display_names": DISPLAY_NAMES,
        "benchmarks": list(BENCHMARKS),
        "row_count": len(gold),
        "parent_prediction_seal_sha256": addendum["parent"][
            "prediction_seal_sha256"
        ],
        "external_prediction_seal_sha256": read_json(
            bench / "results" / EXTERNAL_RUN_ID / "external_prediction_seal.json"
        )["seal_sha256"],
        "gold_commitment_sha256": addendum["parent"]["gold_commitment_sha256"],
        "bootstrap": {
            "unit": "native task cluster",
            "iterations": 10_000,
            "seed": 0,
        },
        "metrics": metrics,
        "paired_exact_mcnemar": pairwise,
        "provider_accounting": accounting,
        "appworld_secondary": _appworld_secondary(gold),
        "interpretation_guardrails": [
            "The two external methods are CEM task adaptations of published workflows, not native-task reproductions.",
            "This addendum was requested after v1 gold was scored, so its inferential comparisons are exploratory and post-hoc.",
            "No v1 prediction, label, sample, prompt, or verdict rule was changed or rerun.",
            "DeepSeek and external-judge outputs are non-authoritative baseline opinions.",
            "Native functional success/failure is not a CEM label.",
            "This pilot evaluates supplied atomic claims, not claim extraction or repository setup.",
            "Failures and INC remain in the unconditional denominator.",
        ],
        "parent_score_report_file_sha256": sha256_file(
            parent_results / "scores" / "comparison.json"
        ),
    }
    summary["report_sha256"] = canonical_sha256(summary)
    results = bench / "results" / EXTERNAL_RUN_ID
    scores = results / "scores"
    write_json(scores / "comparison.json", summary)
    csv_rows = _csv_rows(summary)
    _write_csv(scores / "COMPARISON.csv", csv_rows)
    _write_csv(bench / "results" / "COMPARISON.csv", csv_rows)
    (scores / "COMPARISON.md").write_text(
        _markdown(summary),
        encoding="utf-8",
        newline="\n",
    )
    (scores / "SUMMARY_CN.md").write_text(
        _chinese_summary(summary),
        encoding="utf-8",
        newline="\n",
    )
    _write_environment_receipt(bench, summary)
    return summary


def _verify_external_seal(
    bench: Path,
    inputs: dict[str, dict[str, Any]],
) -> dict[str, dict[str, dict[str, Any]]]:
    results = bench / "results" / EXTERNAL_RUN_ID
    seal_path = results / "external_prediction_seal.json"
    if not seal_path.is_file():
        raise ValueError("external prediction seal is absent")
    seal = read_json(seal_path)
    expected_seal = seal.pop("seal_sha256")
    try:
        if canonical_sha256(seal) != expected_seal:
            raise ValueError("external prediction seal self-hash mismatch")
    finally:
        seal["seal_sha256"] = expected_seal
    if (
        seal["addendum_id"] != ADDENDUM_ID
        or seal["gold_loaded_during_prediction"] is not False
        or seal["post_hoc_extension_disclosed"] is not True
        or set(seal["methods"]) != set(EXTERNAL_METHODS)
    ):
        raise ValueError("external prediction seal policy mismatch")

    predictions: dict[str, dict[str, dict[str, Any]]] = {}
    for method in EXTERNAL_METHODS:
        receipt = read_json(results / "receipts" / f"{method}.json")
        receipt_hash = receipt.pop("receipt_sha256")
        try:
            if canonical_sha256(receipt) != receipt_hash:
                raise ValueError(f"external receipt self-hash mismatch: {method}")
        finally:
            receipt["receipt_sha256"] = receipt_hash
        prediction_path = results / "predictions" / f"{method}.jsonl"
        provider_path = results / "receipts" / f"{method}.provider.jsonl"
        if (
            sha256_file(prediction_path) != receipt["predictions_sha256"]
            or receipt["predictions_sha256"]
            != seal["methods"][method]["predictions_sha256"]
            or sha256_file(provider_path) != receipt["provider_receipts_sha256"]
        ):
            raise ValueError(f"external sealed hash mismatch: {method}")
        rows = _unique_by_case(read_jsonl(prediction_path), f"{method} predictions")
        if set(rows) != set(inputs):
            raise ValueError(f"{method} does not cover the identical parent cohort")
        for case, row in rows.items():
            if (
                row["method_id"] != method
                or row["addendum_id"] != ADDENDUM_ID
                or row["input_sha256"] != inputs[case]["input_sha256"]
                or row["verdict"] not in VERDICTS
            ):
                raise ValueError(f"invalid external prediction binding for {case}")
        predictions[method] = rows
    return predictions


def _pairwise_vs_0x(
    by_method: dict[str, dict[str, dict[str, Any]]],
    gold: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    cases = set(gold)
    if any(set(rows) != cases for rows in by_method.values()):
        raise ValueError("six-method pairwise inputs do not cover identical cases")
    left = "0xreviewer_atomic"
    output: list[dict[str, Any]] = []
    for right in COMBINED_METHODS[1:]:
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
                "accuracy_difference_cluster_bootstrap95": _percentile_interval(
                    differences
                ),
                "discordant": left_only + right_only,
                "exact_mcnemar_p_two_sided": _exact_mcnemar(left_only, right_only),
            }
        )
    return output


def _provider_accounting(
    bench: Path,
    addendum: dict[str, Any],
) -> dict[str, Any]:
    receipts: dict[str, dict[str, Any]] = {}
    for method in CORE_METHODS:
        receipts[method] = read_json(
            bench
            / "results"
            / addendum["parent"]["run_id"]
            / "receipts"
            / f"{method}.json"
        )
    for method in EXTERNAL_METHODS:
        receipts[method] = read_json(
            bench / "results" / EXTERNAL_RUN_ID / "receipts" / f"{method}.json"
        )
    methods = {
        method: {
            "calls": receipt.get("provider_receipt_count", 0),
            "completed_calls": receipt.get("provider_completed_count", 0),
            "error_calls": receipt.get("provider_error_count", 0),
            "requested_model": receipt.get(
                "requested_model",
                "deterministic" if method == "0xreviewer_atomic" else "deepseek-chat",
            ),
            "provider_response_models": receipt.get("provider_response_models", []),
            "usage": receipt.get("usage"),
            "provider_reported_cost_usd": None,
        }
        for method, receipt in receipts.items()
    }
    total_usage = {
        key: sum(
            int((value.get("usage") or {}).get(key, 0)) for value in methods.values()
        )
        for key in ("prompt_tokens", "completion_tokens", "total_tokens")
    }
    return {
        "methods": methods,
        "total_calls": sum(value["calls"] for value in methods.values()),
        "total_completed_calls": sum(
            value["completed_calls"] for value in methods.values()
        ),
        "total_error_calls": sum(value["error_calls"] for value in methods.values()),
        "total_usage": total_usage,
        "cost_note": "Provider responses did not include a monetary cost field.",
    }


def _csv_rows(summary: dict[str, Any]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for scope in ("overall", *BENCHMARKS):
        for method in COMBINED_METHODS:
            report = summary["metrics"][method][scope]
            exact = report["exact_accuracy"]
            cem = report["strict_cem"]
            output.append(
                {
                    "scope": scope,
                    "method": method,
                    "display_name": DISPLAY_NAMES[method],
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
                    "comparison_status": summary["inference_status"],
                }
            )
    return output


def _markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# Six-method RepoExec + DevEval + AppWorld comparison",
        "",
        "> Post-hoc baseline extension: v1 gold was already visible before the two external "
        "methods were added. Their code/prompts predate this benchmark and were hash-bound before "
        "prediction. Treat inferential comparisons as exploratory.",
        "",
        "> Agent-as-a-Judge and CodeVisionary are CEM task adaptations of published workflows, "
        "not native-task reproductions.",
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
        for method in COMBINED_METHODS:
            report = summary["metrics"][method][scope]
            exact = report["exact_accuracy"]
            ci = exact["wilson95"]
            cem = report["strict_cem"]
            lines.append(
                f"| {DISPLAY_NAMES[method]} | {exact['value']:.3f} "
                f"({ci['low']:.3f}-{ci['high']:.3f}) | {report['macro_f1']:.3f} | "
                f"{report['non_inc_coverage']['value']:.3f} | "
                f"{_format(cem['precision']['value'])} | "
                f"{_format(cem['recall']['value'])} | {cem['f1']:.3f} | "
                f"{cem['fp']} ({_format(cem['false_cem_rate']['value'])}) | "
                f"{report['runtime_error_count']} |"
            )
        lines.append("")
    lines.extend(
        (
            "## Paired exact McNemar versus 0xReviewer",
            "",
            "| Scope | Baseline | 0x-only correct | Baseline-only correct | Delta | Bootstrap 95% | p |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        )
    )
    for scope, rows in summary["paired_exact_mcnemar"].items():
        for row in rows:
            ci = row["accuracy_difference_cluster_bootstrap95"]
            lines.append(
                f"| {scope} | {DISPLAY_NAMES[row['method_b']]} | "
                f"{row['a_only_correct']} | {row['b_only_correct']} | "
                f"{row['accuracy_difference_a_minus_b']:.3f} | "
                f"{ci['low']:.3f} to {ci['high']:.3f} | "
                f"{row['exact_mcnemar_p_two_sided']:.6g} |"
            )
    accounting = summary["provider_accounting"]
    lines.extend(
        (
            "",
            "## Provider accounting",
            "",
            "| Method | Calls | Completed | Errors | Total tokens | Served model |",
            "| --- | ---: | ---: | ---: | ---: | --- |",
        )
    )
    for method in COMBINED_METHODS:
        value = accounting["methods"][method]
        usage = value["usage"] or {}
        lines.append(
            f"| {DISPLAY_NAMES[method]} | {value['calls']} | "
            f"{value['completed_calls']} | {value['error_calls']} | "
            f"{usage.get('total_tokens', 0)} | "
            f"{', '.join(value['provider_response_models']) or 'deterministic'} |"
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
        "# 六方法外部 benchmark 对照摘要",
        "",
        "> 这是在 v1 评分后应用户要求增加的 post-hoc baseline extension。两套外部方法的"
        "实现和 prompts 在本 benchmark 之前已用于 Final-151，并在预测前绑定哈希；但由于 "
        "gold 已揭示，统计推断仍应标为探索性。",
        "",
        "> Agent-as-a-Judge 与 CodeVisionary 是公开论文工作流的 CEM 任务适配，不是其"
        "原论文 native task reproduction。",
        "",
        "| 范围 | 方法 | 无条件准确率 | Macro-F1 | 非 INC 覆盖率 | CEM-F1 | False-CEM |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for scope in ("overall", *BENCHMARKS):
        for method in COMBINED_METHODS:
            report = summary["metrics"][method][scope]
            lines.append(
                f"| {scope} | {DISPLAY_NAMES[method]} | "
                f"{report['exact_accuracy']['value']:.3f} | {report['macro_f1']:.3f} | "
                f"{report['non_inc_coverage']['value']:.3f} | "
                f"{report['strict_cem']['f1']:.3f} | "
                f"{report['strict_cem']['fp']} |"
            )
    lines.extend(
        (
            "",
            "所有方法使用相同 144 条输入和相同 deterministic gold。旧 v1 四方法预测未重跑、"
            "未修改；失败与 INC 均保留在无条件分母中。详细置信区间、逐 benchmark 混淆矩阵、"
            "provider token 及配对检验见 `COMPARISON.md` 和 `comparison.json`。",
            "",
        )
    )
    return "\n".join(lines)


def _write_environment_receipt(
    bench: Path,
    summary: dict[str, Any],
) -> None:
    results = bench / "results" / EXTERNAL_RUN_ID
    receipt = {
        "schema_version": "0xreviewer-external-six-method-environment-receipt-v1",
        "addendum_id": ADDENDUM_ID,
        "run_id": EXTERNAL_RUN_ID,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "repository": {
            "head": _git(bench.parent, "rev-parse", "HEAD"),
            "branch": _git(bench.parent, "branch", "--show-current"),
            "benchmark_worktree_state": "uncommitted_local_artifacts",
        },
        "environment": {
            "python": sys.version,
            "python_executable": sys.executable,
            "platform": platform.platform(),
            "packages": {
                name: _package_version(name)
                for name in ("appworld", "datasets", "openai", "pydantic", "scipy")
            },
        },
        "provider_accounting": summary["provider_accounting"],
        "external_prediction_seal_sha256": sha256_file(
            results / "external_prediction_seal.json"
        ),
        "score_report_sha256": sha256_file(results / "scores" / "comparison.json"),
        "addendum_sha256": sha256_file(bench / "external_baseline_addendum.json"),
        "secrets_retained": False,
        "provider_response_content_retained": False,
    }
    receipt["receipt_sha256"] = canonical_sha256(receipt)
    write_json(results / "environment_receipt.json", receipt)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="benchmark")
    args = parser.parse_args(argv)
    summary = score_external_extension(args.root)
    print(
        {
            "status": "scored",
            "row_count": summary["row_count"],
            "methods": len(summary["methods"]),
            "report_sha256": summary["report_sha256"],
        }
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
