"""Recompute the paper's reported numbers from the released predictions and labels.

    python -m experiments.reproduce                  # every section
    python -m experiments.reproduce --quick          # skip the ten-seed bootstrap sweep
    python -m experiments.reproduce --only final151 camera_ready

Sections
  controlled    Tables 2-4, S2, S4 and S5 and Figures S3 and S4: the 144 controlled claims,
                the completeness-gate ablation, paired McNemar tests, the bootstrap-seed sweep
                and the prediction-profile PCA
  native        Tables S6 and S14: native benchmark metrics, the Official-Native control, R2E
  final151      Tables 5, S7, S8 and S15: three label sets, agreement and mismatch counts
  camera_ready  Tables S11-S13: inert dependencies, Scalpel + ECG and runtime
  mechanism     the offline demo and the gate-swap mechanism pilot

Prediction seals are checked before any label is read. Each value is recomputed with the scoring
code that produced the paper's tables and compared with the printed value, listed in
experiments/paper_numbers.json; each section also checks its recomputation against the sealed
score files (the *.matches_sealed rows). Native benchmark metrics need the upstream benchmark
assets and the support-quorum sweep reruns the reviewer on the prepared candidates, so those two
are read from their sealed results. No model is called and nothing under results/ is written;
scratch output goes to runs/reproduce/. The exit status is 1 when any value or check differs.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from decimal import ROUND_HALF_UP, Decimal
from functools import cache
from importlib import import_module
import json
import math
from pathlib import Path
import shutil
import time
from typing import Any

from benchmark.checker_audit import _verify_run
from benchmark.checker_score import _metrics as checker_metrics
from benchmark.common import canonical_sha256, read_json, read_jsonl, sha256_file
from benchmark.external_score import _verify_external_seal
from benchmark.reviewer_score import (
    _attach_external_exact_intervals,
    _verify_reviewer_external_seal,
)
from benchmark.score import (
    _cluster_bootstrap,
    _cluster_difference_bootstrap,
    _exact_mcnemar,
    _percentile_interval,
    _verify_prediction_seal,
)
from experiments import inert_dependency, offline_demo, scalpel_ecg, sealed_reanalysis

_annotation = import_module("0xreviewer.bench.annotation")
_final = import_module("0xreviewer.harness.final_provisional_evaluation")

compute_iaa = _annotation.compute_iaa
load_completed_annotations = _annotation.load_completed_annotations
run_gate_swap = import_module("0xreviewer.harness.gate_swap_experiment").run_controlled
FINAL_METHODS = tuple(_final.METHOD_TO_JUDGE)
COHORTS = _final.COHORTS
score_single_rater_predictions = _final.score_single_rater_predictions

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "benchmark"
RUNS = BENCH / "results"
GOLD = BENCH / "labels" / "gold.jsonl"
FINAL = ROOT / "data" / "frozen" / "final-eval-v2"
AGREEMENT = ROOT / "results" / "final-151-inter-rater-agreement-20260724-v1"
EXPECTED = Path(__file__).with_name("paper_numbers.json")
SCRATCH = ROOT / "runs" / "reproduce"
SECTIONS = ("controlled", "native", "final151", "camera_ready", "mechanism")
BENCHMARKS = ("repoexec", "deveval", "appworld")
SLICES = ("all", *BENCHMARKS)
UNANSWERED = {"inc", "n/a"}

V1 = "external-cem-3bench-v1"
V2 = "external-cem-3bench-v2-six-methods"
V3 = "external-cem-3bench-v3-packaged-checkers"
V4 = "external-cem-3bench-v4-completeness-gate-posthoc"
V5 = "external-cem-3bench-v5-cmu-paper-reviewer-adapter"
FINAL_CHECKERS = "final-151-packaged-checkers-20260724-v1"
# Table 2 rows: row key -> (sealed run, method id).
CONTROLLED = {
    "dynapyt": (V3, "dynapyt_callgraph"),
    "scalpel": (V3, "scalpel_callgraph"),
    "deepseek_metadata": (V1, "deepseek_metadata"),
    "deepseek_text": (V1, "deepseek_text_only"),
    "deepseek_readonly": (V1, "deepseek_readonly_agent"),
    "codevisionary": (V2, "codevisionary_full_repository"),
    "cmu": (V5, "cmu_paper_reviewer_cem_adapter"),
    "agent_as_a_judge": (V2, "agent_as_a_judge_full_repository"),
    "official_native": (V3, "official_native_control"),
    "0xreviewer": (V4, "0xreviewer_atomic"),
}
# Official-Native is a control, not a comparable baseline.
BASELINES = tuple(key for key in CONTROLLED if key not in ("official_native", "0xreviewer"))
# Factors of the evidence completeness gate (0xreviewer.eg.evidence_completeness).
PARSE_FAILURES = {"source_unavailable", "source_empty", "source_unparsable"}
BIND_FAILURES = {
    "scope_unsupported",
    "anchor_missing",
    "target_missing",
    "target_ambiguous",
    "module_empty",
}
METRIC_FIELDS = (
    ("exact", "exact_accuracy"),
    ("macro_f1", "macro_f1"),
    ("cem_f1", "cem_f1"),
    ("false_cem", "false_cem_rate"),
    ("coverage", "coverage"),
)
# Table 5 rows: Final-151 method id -> row key.
FINAL_ROWS = {
    "pure_eg_router": "router",
    "cmu_paper_reviewer_cem_adapter": "cmu",
    "deepseek_readonly_agent": "deepseek_readonly",
    "deepseek_text_only": "deepseek_text",
    "codevisionary_full_repository": "codevisionary",
    "agent_as_a_judge_full_repository": "agent_as_a_judge",
    "always_sup": "always_sup",
    "0xreviewer_evidence_survey": "0xreviewer",
}
OURS_FINAL = "0xreviewer_evidence_survey"
RATER_FORMS = FINAL / "single-rater-code-audited-cutoff-corrected"
ADJUDICATED_FORMS = FINAL / "third-human-adjudicated-cutoff-corrected"
LABELS = {
    "rater_a": RATER_FORMS / "FINAL_151_HUMAN_RATER_A.cutoff-corrected.md",
    "rater_b": RATER_FORMS / "FINAL_151_HUMAN_RATER_B.cutoff-corrected.md",
    "adjudicated": ADJUDICATED_FORMS / "FINAL_151_HUMAN_ADJUDICATED.cutoff-corrected.md",
}
FINAL_PREDICTIONS = (
    ROOT / "results" / "final-151-horizontal-comparison-20260723-v1" / "predictions",
    RUNS / "final-151-v2-cmu-paper-reviewer-adapter" / "predictions",
)
VERDICTS = ("sup", "cem", "part", "inc")
RUNTIME_ROWS = {
    "0xreviewer_atomic": "0xreviewer",
    "cmu_paper_reviewer_cem_adapter": "cmu",
    "agent_as_a_judge_full_repository": "agent_as_a_judge",
    "codevisionary_full_repository": "codevisionary",
}


# -- helpers ------------------------------------------------------------------------------------
def f3(value: float) -> str:
    return f"{value:.3f}"


def span(low: float, high: float, digits: int = 3) -> str:
    return f"{low:.{digits}f}-{high:.{digits}f}"


def yes(condition: bool) -> str:
    return "yes" if condition else "no"


def same_scores(left: Any, right: Any, abs_tol: float = 1e-12) -> bool:
    """Equal in structure and in every non-float value; floats may differ by rounding noise.

    The Final-151 Wilson bounds use statistics.NormalDist, whose quantile can differ in the last
    bit across platforms and builds, so bit-exact equality with the sealed scores is too strict.
    """
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            same_scores(left[key], right[key], abs_tol) for key in left
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            same_scores(a, b, abs_tol) for a, b in zip(left, right)
        )
    if isinstance(left, float) or isinstance(right, float):
        return (
            isinstance(left, (int, float))
            and isinstance(right, (int, float))
            and math.isclose(left, right, rel_tol=0.0, abs_tol=abs_tol)
        )
    return left == right


def ratio(numerator: int, denominator: int) -> str:
    return f"{numerator}/{denominator}"


def half_up(value: float, digits: int) -> str:
    """Round as the printed tables do, from the value's shortest decimal form."""
    return str(Decimal(str(value)).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP))


def leading_variance_share(rows: list[list[float]], components: int = 2) -> float:
    """Share of variance on the leading principal components, by power iteration."""
    n, d = len(rows), len(rows[0])
    means = [sum(column) / n for column in zip(*rows)]
    centered = [[x - m for x, m in zip(row, means)] for row in rows]
    cov = [[sum(r[i] * r[j] for r in centered) / n for j in range(d)] for i in range(d)]
    total = sum(cov[i][i] for i in range(d))
    explained = 0.0
    for _ in range(components):
        # A one-hot block sums to one, so the all-ones vector lies in the null space.
        vector = [math.sin(i + 1.0) for i in range(d)]
        for _ in range(2000):
            product = [sum(a * b for a, b in zip(row, vector)) for row in cov]
            norm = math.sqrt(sum(x * x for x in product))
            vector = [x / norm for x in product]
        value = sum(v * sum(a * b for a, b in zip(row, vector)) for v, row in zip(vector, cov))
        explained += value
        cov = [
            [cov[i][j] - value * vector[i] * vector[j] for j in range(d)] for i in range(d)
        ]
    return explained / total


def by_id(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    result = {row["case_id"]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError("duplicate case identifiers")
    return result


def score_rows(rows: list[dict[str, Any]], gold: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Score one slice as the sealed tables did: checker_score._metrics plus the interval."""
    cases = sorted(gold)
    verdicts = {row["case_id"]: row["verdict"] for row in rows}
    labels = {case: gold[case]["label"] for case in cases}
    prediction = {case: verdicts[case] for case in cases}
    report = checker_metrics(labels, prediction)
    _attach_external_exact_intervals(
        report,
        gold=labels,
        prediction=prediction,
        clusters={case: gold[case]["cluster_id"] for case in cases},
    )
    return report


def summary(prefix: str, report: dict[str, Any]) -> dict[str, str]:
    return {f"{prefix}.{name}": f3(report[field]) for name, field in METRIC_FIELDS}


def exact(gold: dict[str, dict[str, Any]]):
    def metric(rows: list[dict[str, Any]]) -> float:
        return sum(row["verdict"] == gold[row["case_id"]]["label"] for row in rows) / len(rows)

    return metric


# -- controlled suite ---------------------------------------------------------------------------
@cache
def controlled_inputs() -> tuple[dict[str, list[dict[str, Any]]], dict[str, dict[str, Any]]]:
    """Seal-checked controlled-suite predictions, then the gold labels."""
    inputs, v1 = _verify_prediction_seal(BENCH)
    sealed = {V1: v1, V2: _verify_external_seal(BENCH, inputs)}
    _verify_run(BENCH, V3, 144)
    sealed[V3] = {
        method: by_id(read_jsonl(RUNS / V3 / "predictions" / f"{method}.jsonl"))
        for method in read_json(RUNS / V3 / "run_manifest.json")["prediction_files"]
    }
    _verify_reviewer_external_seal(BENCH)
    sealed[V5] = {
        "cmu_paper_reviewer_cem_adapter": by_id(read_jsonl(
            RUNS / V5 / "predictions" / "cmu_paper_reviewer_cem_adapter.jsonl"
        ))
    }
    seal = read_json(RUNS / V4 / "prediction_seal.json")
    path = RUNS / V4 / "predictions" / f"{seal['method_id']}.jsonl"
    body = {key: value for key, value in seal.items() if key != "seal_sha256"}
    if (
        canonical_sha256(body) != seal["seal_sha256"]
        or sha256_file(path) != seal["predictions_sha256"]
    ):
        raise ValueError("completeness-gate prediction seal mismatch")
    sealed[V4] = {seal["method_id"]: by_id(read_jsonl(path))}
    predictions = {
        key: list(sealed[run][method].values()) for key, (run, method) in CONTROLLED.items()
    }
    predictions["0xreviewer_wo_ecg"] = list(sealed[V1]["0xreviewer_atomic"].values())
    predictions["r2e"] = list(sealed[V3]["r2e_equivalence"].values())
    # The labels are read only after every seal has been checked.
    prepare = read_json(RUNS / V1 / "prepare_receipt.json")
    if sha256_file(GOLD) != prepare["gold_commitment_sha256"]:
        raise ValueError("gold labels differ from the committed hash")
    return predictions, by_id(read_jsonl(GOLD))


def section_controlled(quick: bool) -> dict[str, str]:
    predictions, gold = controlled_inputs()
    indexed = {key: by_id(rows) for key, rows in predictions.items()}
    ours, scalpel = indexed["0xreviewer"], indexed["scalpel"]
    subsets = {
        name: {case: row for case, row in gold.items() if name in ("all", row["benchmark"])}
        for name in SLICES
    }

    def right(rows: dict[str, dict[str, Any]], case: str) -> bool:
        return rows[case]["verdict"] == gold[case]["label"]

    out: dict[str, str] = {}
    reports = {
        key: {name: score_rows(predictions[key], cases) for name, cases in subsets.items()}
        for key in CONTROLLED
    }
    sealed = read_json(RUNS / V5 / "scores" / "metrics.json")
    out["main.matches_sealed"] = yes(all(
        reports[key][name] == sealed["metrics"][method][name]
        for key, (_, method) in CONTROLLED.items()
        for name in SLICES
    ))
    for key, report in reports.items():
        overall = report["all"]
        out.update(summary(f"main.{key}", overall))
        out[f"main.{key}.ci"] = span(
            overall["exact_cluster_bootstrap95_low"], overall["exact_cluster_bootstrap95_high"]
        )
        for name in BENCHMARKS:
            if key == "official_native" and name == "deveval":
                continue  # DevEval has no native oracle; the paper prints n/a
            prefix = f"by_benchmark.{name}.{key}"
            out[f"{prefix}.exact"] = f3(report[name]["exact_accuracy"])
            out[f"{prefix}.false_cem"] = f3(report[name]["false_cem_rate"])
            out[f"{prefix}.coverage"] = f3(report[name]["coverage"])
    for name in BENCHMARKS:
        best = max(reports[key][name]["exact_accuracy"] for key in BASELINES)
        out[f"text.best_baseline.{name}"] = f3(best)

    for name in (*BENCHMARKS, "total"):
        rows = list(subsets["all" if name == "total" else name].values())
        counts = Counter(row["label"] for row in rows)
        out[f"composition.{name}.claims"] = str(len(rows))
        out[f"composition.{name}.clusters"] = str(len({row["cluster_id"] for row in rows}))
        for label in ("sup", "cem", "inc"):
            out[f"composition.{name}.{label}"] = str(counts[label])

    p_values = []
    matches = True
    for key in (*BASELINES, "official_native"):
        other = indexed[key]
        ours_only = sum(right(ours, case) and not right(other, case) for case in gold)
        other_only = sum(right(other, case) and not right(ours, case) for case in gold)
        p_value = _exact_mcnemar(ours_only, other_only)
        p_values.append(p_value)
        out[f"mcnemar.{key}.ours_only"] = str(ours_only)
        out[f"mcnemar.{key}.other_only"] = str(other_only)
        out[f"mcnemar.{key}.p"] = f"{p_value:.2e}"
        recorded = sealed["mcnemar_vs_0xreviewer"][CONTROLLED[key][1]]
        matches = matches and (
            recorded["baseline_only_correct"] == ours_only
            and recorded["candidate_only_correct"] == other_only
            and math.isclose(recorded["exact_two_sided_p"], p_value, rel_tol=1e-9)
        )
    out["mcnemar.matches_sealed"] = yes(matches)
    out["mcnemar.all_below_1e-7"] = yes(max(p_values) < 1e-7)

    out["text.correct"] = ratio(sum(right(ours, case) for case in gold), len(gold))
    out["text.lower_bound_above_baselines"] = yes(all(
        reports["0xreviewer"]["all"]["exact_cluster_bootstrap95_low"]
        > reports[key]["all"]["exact_accuracy"]
        for key in BASELINES
    ))
    out["text.static_rung"] = ratio(sum(row["rung"] == "static" for row in ours.values()), len(gold))
    errors = [case for case in gold if not right(ours, case)]
    out["text.errors.cem_answered_sup"] = yes(all(
        gold[case]["label"] == "cem" and ours[case]["verdict"] == "sup" for case in errors
    ))
    out["text.errors.benchmarks"] = ",".join(sorted({gold[case]["benchmark"] for case in errors}))
    gap = (
        reports["0xreviewer"]["all"]["exact_accuracy"] - reports["scalpel"]["all"]["exact_accuracy"]
    )
    interval = _percentile_interval(_cluster_difference_bootstrap(ours, scalpel, gold))
    out["text.gap_vs_scalpel"] = f3(gap)
    out["text.gap_vs_scalpel.ci"] = span(interval["low"], interval["high"])
    mismatches = [case for case in gold if gold[case]["label"] == "cem"]
    out["text.scalpel_cem_found"] = ratio(
        sum(scalpel[case]["verdict"] == "cem" for case in mismatches), len(mismatches)
    )
    supported = [case for case in gold if gold[case]["label"] == "sup"]
    flagged = [case for case in supported if scalpel[case]["verdict"] == "cem"]
    out["text.scalpel_cem_on_sup"] = ratio(len(flagged), len(supported))
    out["text.0xreviewer_sup_on_those"] = ratio(
        sum(ours[case]["verdict"] == "sup" for case in flagged), len(flagged)
    )
    dynapyt = indexed["dynapyt"]
    traced = [case for case, row in dynapyt.items() if row["receipt"]["trace_complete"]]
    out["text.dynapyt_traces"] = str(len(traced))
    out["text.dynapyt_unfinished"] = str(len(dynapyt) - len(traced))
    out["text.dynapyt_traces_all_inc"] = yes(all(dynapyt[c]["verdict"] == "inc" for c in traced))
    out["text.0xreviewer_on_traces"] = ratio(sum(right(ours, c) for c in traced), len(traced))

    # Figure S4(a): PCA of one-hot prediction profiles (eight baselines and 0xReviewer).
    profiles = [
        [
            float(indexed[key][case]["verdict"] == verdict)
            for key in (*BASELINES, "0xreviewer")
            for verdict in VERDICTS
        ]
        for case in sorted(gold)
    ]
    out["embedding.pca_two_component_variance"] = f"{leading_variance_share(profiles):.1%}"

    # Ablation (Tables 4 and S4). Rows (ii) and (iii) apply the gate outcome recorded with every
    # v4 prediction, factor by factor, to the v1 verdicts; (iv) is the sealed v4 run.
    status = {
        case: row["reason_code"].removeprefix("evidence_completeness_")
        for case, row in ours.items()
    }

    def gated(failures: set[str]) -> list[dict[str, Any]]:
        return [
            dict(row, verdict="inc") if status[row["case_id"]] in failures else row
            for row in predictions["0xreviewer_wo_ecg"]
        ]

    variants = {
        "i": predictions["0xreviewer_wo_ecg"],
        "ii": gated(PARSE_FAILURES),
        "iii": gated(PARSE_FAILURES | BIND_FAILURES),
        "iv": predictions["0xreviewer"],
    }
    variant_reports = {name: score_rows(rows, gold) for name, rows in variants.items()}
    for name, report in variant_reports.items():
        out.update(summary(f"ablation.{name}", report))
    out["ablation.i.answered"] = str(sum(r["verdict"] not in UNANSWERED for r in variants["i"]))
    declined = {
        row["case_id"]
        for row in variants["i"]
        if row["verdict"] not in UNANSWERED and ours[row["case_id"]]["verdict"] == "inc"
    }
    out["ablation.gate_declines"] = str(len(declined))
    out["ablation.gate_declines_are_gold_inc"] = yes(
        declined == {case for case in gold if gold[case]["label"] == "inc"}
    )
    for name in BENCHMARKS:
        out[f"ablation.gate_declines.{name}"] = str(
            sum(gold[case]["benchmark"] == name for case in declined)
        )
    out["ablation.route_changes_nothing"] = yes(
        [row["verdict"] for row in variants["iii"]]
        == [ours[row["case_id"]]["verdict"] for row in variants["iii"]]
    )
    for name in BENCHMARKS:
        out.update(summary(f"ablation.i.{name}", score_rows(variants["i"], subsets[name])))
    with (RUNS / "ablations" / "evidence-completeness-v1-v4" / "COMPARISON.csv").open(
        encoding="utf-8"
    ) as handle:
        recorded = {row["variant"]: row for row in csv.DictReader(handle)}
    out["ablation.matches_sealed"] = yes(all(
        float(recorded[variant][field]) == variant_reports[name][field]
        for variant, name in (("sealed_v1", "i"), ("completeness_gate_v4", "iv"))
        for _, field in METRIC_FIELDS
    ))
    with (RUNS / "ablations" / "quorum-sweep-v1" / "COMPARISON.csv").open(encoding="utf-8") as f:
        sweep = list(csv.DictReader(f))
    settings = {tuple(row[field] for _, field in METRIC_FIELDS) for row in sweep}
    out["ablation.v.quorums"] = str(len(sweep))
    out["ablation.v.metrics_constant"] = yes(len(settings) == 1)
    for (name, _), value in zip(METRIC_FIELDS, next(iter(settings))):
        out[f"ablation.v.{name}"] = f3(float(value))
    for name, field in METRIC_FIELDS:
        change = variant_reports["iv"][field] - variant_reports["i"][field]
        out[f"ablation.delta.{name}"] = f"{change:+.3f}"

    if not quick:
        lows, highs, gap_lows = [], [], []
        for seed in range(10):
            values = _cluster_bootstrap(predictions["0xreviewer"], gold, exact(gold), seed=seed)
            interval = _percentile_interval(values)
            lows.append(interval["low"])
            highs.append(interval["high"])
            difference = _cluster_difference_bootstrap(ours, scalpel, gold, seed=seed)
            gap_lows.append(_percentile_interval(difference)["low"])
        out["seeds.exact_low"] = span(min(lows), max(lows))
        out["seeds.exact_high"] = "/".join(sorted({f3(high) for high in highs}))
        out["seeds.gap_low"] = span(min(gap_lows), max(gap_lows))
    return out


# -- native metrics and controls ----------------------------------------------------------------
def section_native(quick: bool) -> dict[str, str]:
    del quick
    predictions, gold = controlled_inputs()
    out: dict[str, str] = {}
    sealed = read_json(RUNS / "external-native-metrics-v1" / "metrics.json")
    body = {key: value for key, value in sealed.items() if key != "result_seal_sha256"}
    if canonical_sha256(body) != sealed["result_seal_sha256"]:
        raise ValueError("native metric result seal mismatch")
    repoexec, deveval = sealed["repoexec"], sealed["deveval"]
    out["native.repoexec.dir_all_functions"] = f3(repoexec["dir_all_functions_official_dir_sh"])
    out["native.repoexec.dir_non_contained"] = f3(repoexec["dir_non_contained_only"])
    out["native.deveval.recall_at_1"] = f3(deveval["same_candidate_as_cem"]["recall_at_k"]["1"])
    for k in ("3", "5", "10"):
        recall = deveval["multi_sample_secondary_condition"]["recall_at_k"][k]
        out[f"native.deveval.recall_at_{k}"] = f3(recall)
    appworld = [
        row
        for row in sealed["cem_label_provenance"]["native_success_crosscheck"]
        if row["benchmark"] == "appworld"
    ]
    total = sum(row["count"] for row in appworld)
    success = [row for row in appworld if row["native_success"] == "true"]
    out["native.appworld.task_success"] = f3(sum(row["count"] for row in success) / total)
    out["native.appworld.required_api_and_success"] = f3(
        sum(row["count"] for row in success if row["label"] == "sup") / total
    )

    official = predictions["official_native"]
    for name in (*BENCHMARKS, "total"):
        rows = [r for r in official if name in ("total", gold[r["case_id"]]["benchmark"])]
        decided = [row for row in rows if row["verdict"] not in UNANSWERED]
        correct = sum(row["verdict"] == gold[row["case_id"]]["label"] for row in decided)
        out[f"official_native.{name}.decided"] = ratio(len(decided), len(rows))
        out[f"official_native.{name}.correct"] = str(correct)

    # R2E answers on its own functional-equivalence axis, scored against the released native
    # test outcome as in benchmark.checker_score.
    conclusive = [
        row for row in predictions["r2e"]
        if row["benchmark"] == "repoexec"
        and row["receipt"]["functional_status"] in ("equivalent", "non_equivalent")
    ]
    agree = sum(
        (row["receipt"]["functional_status"] == "equivalent")
        == bool(gold[row["case_id"]].get("native_success"))
        for row in conclusive
    )
    out["r2e.repoexec.conclusive"] = ratio(len(conclusive), 48)
    out["r2e.repoexec.agreement"] = f3(agree / len(conclusive))
    recorded = read_json(RUNS / V3 / "scores" / "metrics.json")["r2e_functional_secondary_axis"]
    out["r2e.matches_sealed"] = yes(
        recorded["conclusive_n"] == len(conclusive)
        and recorded["agreement_with_released_native_pass_on_conclusive"] == agree / len(conclusive)
    )
    return out


# -- Final-151 ----------------------------------------------------------------------------------
def section_final151(quick: bool) -> dict[str, str]:
    del quick
    scratch = SCRATCH / "final-151"
    shutil.rmtree(scratch, ignore_errors=True)
    predictions = scratch / "predictions"
    predictions.mkdir(parents=True)
    for method in FINAL_METHODS:
        for cohort in COHORTS:
            name = f"{method}__{cohort}.jsonl"
            source = next(root / name for root in FINAL_PREDICTIONS if (root / name).is_file())
            shutil.copyfile(source, predictions / name)

    out: dict[str, str] = {}
    scores: dict[str, dict[str, Any]] = {}
    compared = (
        "labels_sha256",
        "label_counts_by_cohort",
        "prevalence_cohort",
        "metrics",
        "pairwise_exact_mcnemar",
        "pairwise_exact_mcnemar_by_cohort",
    )
    for rater, labels in LABELS.items():
        receipts: dict[str, Path] = {}
        if rater == "adjudicated":
            receipts = {
                "adjudication_receipt_path": ADJUDICATED_FORMS / "adjudication_receipt.json",
                "ground_truth_audit_path": AGREEMENT / "adjudicated-ground-truth-audit.json",
            }
        scores[rater] = score_single_rater_predictions(
            labels_path=labels,
            dataset_path=FINAL / "prediction_records.jsonl",
            assignments_path=FINAL / "cohort_assignments.jsonl",
            predictions_dir=predictions,
            out_dir=scratch / f"{rater}-scores",
            **receipts,
        )
        sealed = read_json(AGREEMENT / f"{rater.replace('_', '-')}-scores" / "comparison.json")
        out[f"final151.{rater}.matches_sealed"] = yes(
            all(same_scores(scores[rater][key], sealed[key]) for key in compared)
        )

    def cohort(rater: str, method: str, name: str = "accuracy") -> dict[str, Any]:
        return scores[rater]["metrics"][method][name]

    for method, key in FINAL_ROWS.items():
        prefix = f"final151.table.{key}"
        out[f"{prefix}.rater_a"] = f3(cohort("rater_a", method)["exact_accuracy"]["value"])
        out[f"{prefix}.rater_b"] = f3(cohort("rater_b", method)["exact_accuracy"]["value"])
        adjudicated = cohort("adjudicated", method)
        wilson = adjudicated["exact_accuracy"]["wilson95"]
        out[f"{prefix}.adjudicated"] = f3(adjudicated["exact_accuracy"]["value"])
        out[f"{prefix}.ci"] = span(wilson["low"], wilson["high"])
        out[f"{prefix}.macro_f1"] = f3(adjudicated["macro_f1"])
        out[f"{prefix}.false_cem"] = f3(adjudicated["strict_cem"]["false_positive_rate"]["value"])
        out[f"{prefix}.coverage"] = f3(adjudicated["non_inc_coverage"]["value"])

    def final_summary(prefix: str, value: dict[str, Any]) -> dict[str, str]:
        return {
            f"{prefix}.exact": f3(value["exact_accuracy"]["value"]),
            f"{prefix}.macro_f1": f3(value["macro_f1"]),
            f"{prefix}.coverage": f3(value["non_inc_coverage"]["value"]),
            f"{prefix}.cem_f1": f3(value["strict_cem"]["f1"]),
            f"{prefix}.false_cem": f3(value["strict_cem"]["false_positive_rate"]["value"]),
        }

    for rater in LABELS:
        out.update(final_summary(f"final151.labels.{rater}", cohort(rater, OURS_FINAL)))
        best = max(FINAL_METHODS, key=lambda method: cohort(rater, method)["macro_f1"])
        out[f"final151.labels.{rater}.highest_macro_f1"] = FINAL_ROWS[best]
    out.update(final_summary("final151.all", cohort("adjudicated", OURS_FINAL, "all")))

    def p_value(left: str, right: str, name: str | None) -> float:
        adjudicated = scores["adjudicated"]
        rows = (
            adjudicated["pairwise_exact_mcnemar_by_cohort"][name]
            if name
            else adjudicated["pairwise_exact_mcnemar"]
        )
        return next(
            row["p_value_two_sided"]
            for row in rows
            if {row["first"], row["second"]} == {left, right}
        )

    out["final151.p.constant_vs_0xreviewer.accuracy"] = f3(
        p_value("always_sup", OURS_FINAL, "accuracy")
    )
    out["final151.p.constant_vs_0xreviewer.all"] = f3(p_value("always_sup", OURS_FINAL, None))
    constant = cohort("adjudicated", "always_sup")["exact_accuracy"]["value"]
    others = [method for method in FINAL_METHODS if method not in ("always_sup", OURS_FINAL)]
    out["final151.constant_beats_others_below_0.03"] = yes(all(
        constant > cohort("adjudicated", method)["exact_accuracy"]["value"]
        and p_value("always_sup", method, "accuracy") < 0.03
        for method in others
    ))

    missed_as: set[str] = set()
    for name in ("accuracy", "all"):
        value = cohort("adjudicated", OURS_FINAL, name)
        cem = value["strict_cem"]
        prefix = f"final151.mismatch.{name}"
        out[f"{prefix}.claims"] = str(value["total"])
        out[f"{prefix}.gold_cem"] = str(cem["tp"] + cem["fn"])
        out[f"{prefix}.predicted_cem"] = str(cem["tp"] + cem["fp"])
        out[f"{prefix}.hit"] = str(cem["tp"])
        out[f"{prefix}.precision"] = ratio(cem["tp"], cem["tp"] + cem["fp"])
        out[f"{prefix}.recall"] = ratio(cem["tp"], cem["tp"] + cem["fn"])
        out[f"{prefix}.false_cem"] = ratio(cem["fp"], cem["fp"] + cem["tn"])
        missed = {
            verdict: count
            for verdict, count in value["confusion"]["cem"].items()
            if verdict != "cem" and count
        }
        missed_as.update(missed)
        out[f"{prefix}.missed_as"] = ",".join(f"{k}:{v}" for k, v in sorted(missed.items()))
    out["final151.mismatch.missed_only_as_part_or_inc"] = yes(missed_as <= {"part", "inc"})
    accuracy = cohort("adjudicated", OURS_FINAL)
    recall = accuracy["strict_cem"]["recall"]["wilson95"]
    out["final151.mismatch.accuracy.recall_wilson"] = span(recall["low"], recall["high"], 2)
    counts = accuracy["prediction_counts"]
    out["final151.referral.non_sup"] = ratio(
        accuracy["total"] - counts.get("sup", 0), accuracy["total"]
    )
    for verdict in VERDICTS:
        out[f"final151.referral.{verdict}"] = str(counts.get(verdict, 0))
    out["final151.cem_labels_in_accuracy_cohort"] = str(
        scores["adjudicated"]["label_counts_by_cohort"]["accuracy"].get("cem", 0)
    )

    labels = {
        rater: {label.claim_id: label.verdict.value for label in load_completed_annotations(path)}
        for rater, path in LABELS.items()
    }
    first, second = labels["rater_a"], labels["rater_b"]
    claims = sorted(first)
    report = compute_iaa([LABELS["rater_a"], LABELS["rater_b"]])
    verdict = {item.metric: item.score for item in report.metrics if item.field == "verdict"}
    out["agreement.observed"] = f3(verdict["percent_agreement"])
    out["agreement.kappa"] = f3(verdict["cohen_kappa"])
    out["agreement.disagreements"] = str(sum(first[c] != second[c] for c in claims))
    out["agreement.consensus_cem"] = str(report.consensus_cem_items)
    for rater, rows in labels.items():
        tally = Counter(rows.values())
        for value in VERDICTS:
            out[f"agreement.counts.{rater}.{value}"] = str(tally[value])
    adjudicated = Counter(labels["adjudicated"].values())
    out["agreement.adjudicated_cem_share"] = f"{adjudicated['cem'] / len(claims):.1%}"
    out["agreement.wired_at_least_partly"] = ratio(
        adjudicated["sup"] + adjudicated["part"], len(claims)
    )
    for value in VERDICTS:
        both = sum(first[c] == value and second[c] == value for c in claims)
        marginal = sum(first[c] == value for c in claims) + sum(second[c] == value for c in claims)
        out[f"agreement.positive.{value}"] = f3(2 * both / marginal)
    sealed = read_json(AGREEMENT / "IAA.json")
    recorded = {
        item["metric"]: item["score"] for item in sealed["metrics"] if item["field"] == "verdict"
    }
    out["agreement.matches_sealed"] = yes(recorded == verdict)

    # The two program-analysis checkers on Final-151 (Section 5): no scorable verdict.
    _verify_run(BENCH, FINAL_CHECKERS, len(claims))
    for method, key in (("scalpel_callgraph", "scalpel"), ("dynapyt_callgraph", "dynapyt")):
        rows = read_jsonl(RUNS / FINAL_CHECKERS / "predictions" / f"{method}.jsonl")
        resolved = sum(row["verdict"] not in UNANSWERED for row in rows)
        out[f"final151.checkers.{key}.resolved"] = ratio(resolved, len(rows))
    return out


# -- camera-ready analyses ----------------------------------------------------------------------
def section_camera_ready(quick: bool) -> dict[str, str]:
    del quick
    out: dict[str, str] = {}
    for version in ("v2", "v1"):
        result = inert_dependency.run(version, SCRATCH / f"inert-dependency-{version}")
        out[f"inert.{version}.matches_sealed"] = yes(not result["rows_differing_from_sealed"])
        for rung in ("static", "trajectory"):
            score = result[rung]
            prefix = f"inert.{version}.{rung}"
            out[f"{prefix}.correct"] = ratio(score["correct"], score["n"])
            out[f"{prefix}.cem_found"] = ratio(score["cem_found"], score["cem_total"])
            out[f"{prefix}.false_cem"] = ratio(score["false_cem"], score["non_cem"])
        if version == "v2":
            for shape, value in result["by_shape"].items():
                for rung in ("static", "trajectory"):
                    out[f"inert.v2.shape.{shape}.{rung}"] = str(value[rung].get(value["label"], 0))
            # Without the parse and bind factors the trajectory rung would call these CEM.
            rows = read_json(SCRATCH / "inert-dependency-v2" / "predictions.json")
            anchorless = [row for row in rows if row["shape"] == "missing_anchor"]
            out["inert.v2.missing_anchor_cem_without_gate"] = ratio(
                sum(row["trajectory_raw"] == "cem" for row in anchorless), len(anchorless)
            )
        else:
            # v1 named a callable, which the module-level proxy cannot stand in for.
            rows = read_json(SCRATCH / "inert-dependency-v1" / "predictions.json")
            calling = [row for row in rows if row["shape"] in ("reachable_call", "discarded_output")]
            out["inert.v1.calling_cases_inc"] = ratio(
                sum(row["trajectory"] == "inc" for row in calling), len(calling)
            )

    result = scalpel_ecg.score(SCRATCH / "scalpel-ecg")
    out["scalpel_ecg.matches_sealed"] = yes(result["matches_sealed"])
    for method, row in result["table"].items():
        for name in ("exact", "macro_f1", "cem_f1", "false_cem"):
            out[f"scalpel_ecg.{method}.{name}"] = f3(row[name])
        out[f"scalpel_ecg.{method}.answered"] = str(row["answered"])
    _, rows = scalpel_ecg.verify_seal()
    _, gold = controlled_inputs()
    original = by_id(rows["scalpel_original"])
    gated = by_id(rows["scalpel_plus_ecg_unresolved_abstention"])
    out["scalpel_ecg.parse_bind_only_unchanged"] = yes(all(
        row["verdict"] == original[row["case_id"]]["verdict"] for row in rows["scalpel_plus_ecg"]
    ))
    withdrawn = [
        c for c in gold if original[c]["verdict"] == "cem" and gated[c]["verdict"] == "inc"
    ]
    out["scalpel_ecg.false_cem_removed"] = str(sum(gold[c]["label"] != "cem" for c in withdrawn))
    out["scalpel_ecg.true_cem_withdrawn"] = str(sum(gold[c]["label"] == "cem" for c in withdrawn))
    answered = Counter(row["verdict"] for row in gated.values() if row["verdict"] != "inc")
    out["scalpel_ecg.answered_sup"] = str(answered["sup"])
    out["scalpel_ecg.answered_cem"] = str(answered["cem"])

    # Table S13 prints the per-claim runtimes the re-analysis recomputes from the sealed
    # predictions (seconds to three decimals, totals to one), rounded half up once more.
    reanalysis = sealed_reanalysis.run(SCRATCH / "sealed-reanalysis.json")
    out["reanalysis.matches_sealed"] = yes(reanalysis["matches_sealed"])
    for method, value in reanalysis["R4_runtime_from_sealed_predictions"].items():
        digits = 3 if value["p50_s"] < 1 else 2
        prefix = f"runtime.{RUNTIME_ROWS[method]}"
        out[f"{prefix}.p50"] = half_up(value["p50_s"], digits)
        out[f"{prefix}.p95"] = half_up(value["p95_s"], digits)
        out[f"{prefix}.total"] = half_up(value["total_s"], 1 if value["total_s"] < 10 else 0)
    return out


# -- mechanism ----------------------------------------------------------------------------------
def section_mechanism(quick: bool) -> dict[str, str]:
    del quick
    demo = offline_demo.run()
    out = {
        "demo.fixtures": str(demo["fixtures"]),
        "demo.base_correct": ratio(demo["base_correct"], demo["fixtures"]),
        "demo.combined_correct": ratio(demo["combined_correct"], demo["fixtures"]),
        "demo.new_false_cem": str(demo["new_false_cem"]),
        "demo.overbroad_probe_rejected": yes(demo["overbroad_probe_rejected"]),
    }
    for defect, verdict in demo["dynamic"].items():
        out[f"demo.dynamic.{defect}"] = verdict

    scratch = SCRATCH / "gate-swap"
    shutil.rmtree(scratch, ignore_errors=True)
    run_gate_swap(
        out_dir=scratch,
        provider="fake",
        model_id="offline-fake",
        candidate_budget=4,
        env_file=scratch.with_name("unused.env"),  # never created, so nothing is loaded
    )
    report = read_json(scratch / "report.json")
    with (RUNS / "ablations" / "acceptance-gate-mechanism-pilot" / "COMPARISON.csv").open(
        encoding="utf-8"
    ) as handle:
        sealed = {row["arm"]: row for row in csv.DictReader(handle)}
    arms = {arm["arm"]: arm for arm in report["arm_results"]}
    out["gate_swap.arms"] = str(len(arms))
    fields = (
        ("precision", "claim_precision"),
        ("recall", "claim_recall"),
        ("f1", "claim_f1"),
        ("false_cem_rate", "false_cem_rate"),
        ("coverage", "coverage"),
        ("delta_f1", "test_delta"),
    )
    # The sealed pilot summary names one admitted probe per arm and rounds the test delta, so the
    # rerun must admit that probe and agree on every metric up to rounding (docs/REPRODUCE.md).
    same = set(sealed) == set(arms)
    for name, arm in arms.items():
        admitted = [probe.removeprefix("probe:") for probe in arm["accepted_probe_ids"]]
        out[f"gate_swap.{name}.admitted_probes"] = ",".join(admitted)
        out[f"gate_swap.{name}.f1"] = f3(arm["claim_f1"])
        out[f"gate_swap.{name}.false_cem"] = f3(arm["false_cem_rate"])
        out[f"gate_swap.{name}.coverage"] = f3(arm["coverage"])
        row = sealed.get(name, {})
        same = same and row.get("accepted_probe") in admitted and all(
            math.isclose(float(row[column]), float(arm[field]), abs_tol=1e-9)
            for column, field in fields
        )
    out["gate_swap.matches_sealed"] = yes(same)
    scores = {
        (arm["claim_f1"], arm["false_cem_rate"], arm["coverage"]) for arm in arms.values()
    }
    out["gate_swap.arms_tie"] = yes(len(scores) == 1)
    return out


RUNNERS = {
    "controlled": section_controlled,
    "native": section_native,
    "final151": section_final151,
    "camera_ready": section_camera_ready,
    "mechanism": section_mechanism,
}


SEALED_CHECK = {"paper": "yes", "where": "sealed result files"}


def compare(
    section: str, computed: dict[str, str], expected: dict[str, dict[str, str]], quick: bool
) -> list[dict[str, str]]:
    """One row per printed value, plus one per check against the sealed result files."""
    checks = {key: SEALED_CHECK for key in computed if key.endswith("matches_sealed")}
    rows = []
    for key, spec in {**expected, **checks}.items():
        if key not in computed:
            status = "skipped" if quick and key.startswith("seeds.") else "missing"
        else:
            status = "ok" if computed[key] == spec["paper"] else "DIFFERS"
        rows.append({
            "section": section,
            "kind": "sealed" if spec is SEALED_CHECK else "paper",
            "key": key,
            "where": spec["where"],
            "paper": spec["paper"],
            "reproduced": computed.get(key, ""),
            "status": status,
        })
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--only", nargs="+", choices=SECTIONS, default=list(SECTIONS))
    parser.add_argument("--quick", action="store_true", help="skip the bootstrap-seed sweep")
    parser.add_argument("--all", action="store_true", help="also print the matching values")
    args = parser.parse_args(argv)
    expected = json.loads(EXPECTED.read_text(encoding="utf-8"))
    SCRATCH.mkdir(parents=True, exist_ok=True)
    report: list[dict[str, str]] = []
    computed_by_section: dict[str, dict[str, str]] = {}
    for section in args.only:
        started = time.monotonic()
        computed = RUNNERS[section](args.quick)
        computed_by_section[section] = computed
        rows = compare(section, computed, expected.get(section, {}), args.quick)
        report.extend(rows)
        tally = Counter(row["status"] for row in rows)
        notes = [f"{tally[s]} {s.lower()}" for s in ("DIFFERS", "missing", "skipped") if tally[s]]
        print(f"{section:<13} {tally['ok']:>3} reproduced"
              + "".join(f", {note}" for note in notes)
              + f"  ({time.monotonic() - started:.1f} s)")
        for row in rows:
            if args.all or row["status"] in ("DIFFERS", "missing"):
                print(f"  {row['status']:<8} {row['key']:<48} paper {row['paper']:<13} "
                      f"got {row['reproduced']:<13} [{row['where']}]")
    (SCRATCH / "report.json").write_text(
        json.dumps({"comparison": report, "computed": computed_by_section}, indent=1,
                   ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    counts = {
        kind: (
            sum(row["status"] == "ok" for row in report if row["kind"] == kind),
            sum(row["kind"] == kind for row in report),
        )
        for kind in ("paper", "sealed")
    }
    failed = [row for row in report if row["status"] in ("DIFFERS", "missing")]
    skipped = sum(row["status"] == "skipped" for row in report)
    print(f"{counts['paper'][0]} of {counts['paper'][1]} paper values"
          + (f" ({skipped} skipped by --quick)" if skipped else "")
          + f" and {counts['sealed'][0]} of {counts['sealed'][1]} sealed-result checks reproduced;"
          " details in runs/reproduce/report.json")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
