"""Run the offline paper ship-list experiments.

The command performs no model calls. It refreshes the external v5 score table
with credible exact-accuracy intervals, builds the three-label Final-151
sensitivity table from existing scores, and sweeps the frozen evidence quorum
on the sealed external atomic cohort.
"""

from __future__ import annotations

import argparse
import csv
from fractions import Fraction
from importlib import import_module
import json
from pathlib import Path
from typing import Any

from benchmark.checker_common import (
    canonical_sha256,
    read_jsonl,
    sha256_file,
    write_json,
)
from benchmark.completeness_rerun import _verified_self_hash
from benchmark.reviewer_score import score_external
from benchmark.score import _metrics


SENSITIVITY_RUN = "final-151-inter-rater-agreement-20260724-v1"
QUORUM_RUN = "quorum-sweep-v1"
QUORUMS = (
    Fraction(1, 2),
    Fraction(11, 20),
    Fraction(3, 5),
    Fraction(13, 20),
    Fraction(2, 3),
    Fraction(7, 10),
    Fraction(3, 4),
    Fraction(4, 5),
    Fraction(17, 20),
    Fraction(9, 10),
    Fraction(19, 20),
    Fraction(1, 1),
)


def build_three_label_sensitivity(repo: Path) -> dict[str, Any]:
    root = repo / "results" / SENSITIVITY_RUN
    references = {
        "rater_a": root / "rater-a-scores" / "comparison.json",
        "rater_b": root / "rater-b-scores" / "comparison.json",
        "adjudicated": root / "adjudicated-scores" / "comparison.json",
    }
    payloads = {
        name: json.loads(path.read_text(encoding="utf-8"))
        for name, path in references.items()
    }
    if payloads["adjudicated"].get("formal_gold") is not True:
        raise ValueError("adjudicated Final-151 source is not formal gold")
    method_sets = {
        name: set(payload["metrics"]) for name, payload in payloads.items()
    }
    if len({frozenset(methods) for methods in method_sets.values()}) != 1:
        raise ValueError(f"three-label method sets differ: {method_sets}")
    methods = sorted(next(iter(method_sets.values())))

    rows: list[dict[str, Any]] = []
    for slice_name in ("accuracy", "all", "prevalence"):
        ranks = {
            reference: {
                metric: _descending_ranks(
                    {
                        method: _metric_value(
                            payloads[reference]["metrics"][method][slice_name],
                            metric,
                        )
                        for method in methods
                    }
                )
                for metric in ("exact_accuracy", "macro_f1", "cem_f1")
            }
            for reference in references
        }
        for method in methods:
            row: dict[str, Any] = {"slice": slice_name, "method": method}
            for reference in references:
                report = payloads[reference]["metrics"][method][slice_name]
                prefix = f"{reference}_"
                row.update(
                    {
                        prefix + "exact_accuracy": report["exact_accuracy"]["value"],
                        prefix + "exact_rank": ranks[reference]["exact_accuracy"][method],
                        prefix + "macro_f1": report["macro_f1"],
                        prefix + "macro_f1_rank": ranks[reference]["macro_f1"][method],
                        prefix + "coverage": report["non_inc_coverage"]["value"],
                        prefix + "cem_f1": report["strict_cem"]["f1"],
                        prefix + "cem_f1_rank": ranks[reference]["cem_f1"][method],
                        prefix
                        + "false_cem_rate": report["strict_cem"][
                            "false_positive_rate"
                        ]["value"],
                    }
                )
            rows.append(row)

    output = root / "three-label-sensitivity"
    _write_csv(output / "COMPARISON.csv", rows)
    _write_sensitivity_markdown(output / "COMPARISON.md", rows)
    manifest = {
        "schema_version": "final151-three-label-sensitivity-v1",
        "result_type": "annotation_sensitivity_not_independent_rerun",
        "model_calls": 0,
        "slices": ["accuracy", "all", "prevalence"],
        "methods": methods,
        "source_scores": {
            name: {
                "path": str(path.relative_to(repo)).replace("\\", "/"),
                "sha256": sha256_file(path),
                "formal_gold": payloads[name].get("formal_gold", False),
                "label_status": payloads[name].get("label_status"),
            }
            for name, path in references.items()
        },
        "row_count": len(rows),
    }
    manifest["manifest_sha256"] = canonical_sha256(manifest)
    write_json(output / "manifest.json", manifest)
    return manifest


def run_quorum_sweep(repo: Path) -> dict[str, Any]:
    bench = repo / "benchmark"
    source = bench / "results" / "external-cem-3bench-v4-completeness-gate-posthoc"
    receipt = _verified_self_hash(source / "prediction_receipt.json", "receipt_sha256")
    seal = _verified_self_hash(source / "prediction_seal.json", "seal_sha256")
    inputs_path = bench / "work" / "private_inputs.jsonl"
    if (
        receipt["gold_loaded_during_prediction"] is not False
        or seal["gold_loaded_during_prediction"] is not False
        or sha256_file(inputs_path) != receipt["input_sha256"]
    ):
        raise ValueError("quorum source is not the sealed label-free v4 cohort")
    inputs = sorted(read_jsonl(inputs_path), key=lambda row: str(row["case_id"]))
    if len(inputs) != 144:
        raise ValueError("quorum sweep requires exactly 144 external cases")

    predictions_by_quorum = {
        quorum: [_run_atomic_with_quorum(row, quorum) for row in inputs]
        for quorum in QUORUMS
    }
    frozen_predictions = {
        str(row["case_id"]): str(row["verdict"])
        for row in read_jsonl(source / "predictions" / "0xreviewer_atomic.jsonl")
    }
    transferred = {
        row["case_id"]: row["verdict"]
        for row in predictions_by_quorum[Fraction(2, 3)]
    }
    if transferred != frozen_predictions:
        raise ValueError("2/3 quorum replay differs from sealed v4 predictions")

    # Gold is opened only after every label-free threshold replay is materialized.
    gold_path = bench / "labels" / "gold.jsonl"
    gold_rows = read_jsonl(gold_path)
    gold = {str(row["case_id"]): row for row in gold_rows}
    if set(gold) != {str(row["case_id"]) for row in inputs}:
        raise ValueError("quorum input/gold case sets differ")

    rows: list[dict[str, Any]] = []
    for quorum, predictions in predictions_by_quorum.items():
        report = _metrics(predictions, gold)
        cem = report["strict_cem"]
        rows.append(
            {
                "quorum": float(quorum),
                "quorum_fraction": f"{quorum.numerator}/{quorum.denominator}",
                "frozen_setting": quorum == Fraction(2, 3),
                "n": report["n"],
                "clusters": report["cluster_count"],
                "exact_accuracy": report["exact_accuracy"]["value"],
                "macro_f1": report["macro_f1"],
                "coverage": report["non_inc_coverage"]["value"],
                "cem_f1": cem["f1"],
                "false_cem_rate": cem["false_cem_rate"]["value"],
            }
        )

    output = bench / "results" / "ablations" / QUORUM_RUN
    _write_csv(output / "COMPARISON.csv", rows)
    _write_plain_markdown(output / "COMPARISON.md", rows)
    _write_quorum_svg(output / "quorum_sweep.svg", rows)
    manifest = {
        "schema_version": "external-atomic-quorum-sweep-v1",
        "result_type": "post_hoc_offline_mechanism_sensitivity",
        "model_calls": 0,
        "source_run_id": "external-cem-3bench-v4-completeness-gate-posthoc",
        "source_prediction_seal_sha256": seal["seal_sha256"],
        "label_free_inputs_sha256": sha256_file(inputs_path),
        "gold_commitment_sha256": sha256_file(gold_path),
        "quorum_role": (
            "positive evidence support only; complete-route invocation absence remains "
            "governed by the deterministic completeness gate"
        ),
        "weights": {
            "invocation": 1.0,
            "literal_presence": 0.5,
            "missing": 0.0,
        },
        "quorums": [row["quorum_fraction"] for row in rows],
        "frozen_quorum": "2/3",
        "row_count": len(rows),
    }
    manifest["manifest_sha256"] = canonical_sha256(manifest)
    write_json(output / "manifest.json", manifest)
    return manifest


def _run_atomic_with_quorum(
    value: dict[str, Any], quorum: Fraction
) -> dict[str, Any]:
    """Replay the v4 atomic route with a parameterized positive-support quorum."""

    from benchmark.run import dependency_aliases
    EvidenceQueryAtom = import_module("0xreviewer.claims.evidence_query").EvidenceQueryAtom
    _evidence_completeness = import_module("0xreviewer.eg.evidence_completeness")
    inspect_python_evidence = _evidence_completeness.inspect_python_evidence
    _repository_survey = import_module("0xreviewer.eg.repository_survey")
    EvidenceLevel = _repository_survey.EvidenceLevel
    RepositoryEvidenceSurveyor = _repository_survey.RepositoryEvidenceSurveyor
    _schema = import_module("0xreviewer.schema")
    Claim = _schema.Claim
    Submission = _schema.Submission

    claim = Claim.model_validate(value["claim"])
    submission = Submission.model_validate(value["submission"])
    source_path = Path(submission.repo_path or "") / "main.py"
    try:
        source = source_path.read_text(encoding="utf-8")
    except OSError:
        source = None
    declared_scope = submission.meta.get("evidence_scope")
    if declared_scope is None and value.get("protected_source") is True:
        declared_scope = "module"
    completeness = inspect_python_evidence(
        source,
        claim.demo_anchor,
        scope=declared_scope,
        pointer="main.py",
    )
    verdict = "inc"
    if completeness.complete:
        atom = EvidenceQueryAtom(
            name=claim.dependency,
            aliases=dependency_aliases(claim.dependency),
        )
        survey = RepositoryEvidenceSurveyor().survey(
            submission,
            (atom,),
            claim=claim,
        )
        route_complete = "main.py" in survey.entry_files and len(survey.atoms) == 1
        if route_complete:
            observed = survey.atoms[0]
            if observed.level >= EvidenceLevel.REPO_INVOKED:
                supports = Fraction(1, 1) >= quorum
                if not supports:
                    verdict = "part"
                elif observed.non_production_only or survey.contribution_defects:
                    verdict = "part"
                else:
                    verdict = "sup"
            else:
                # The negative path is authorized by target/route completeness, not
                # by the positive-support quorum.
                verdict = "cem"
    return {"case_id": str(value["case_id"]), "verdict": verdict}


def _metric_value(report: dict[str, Any], metric: str) -> float:
    if metric == "exact_accuracy":
        return float(report["exact_accuracy"]["value"])
    if metric == "macro_f1":
        return float(report["macro_f1"])
    if metric == "cem_f1":
        return float(report["strict_cem"]["f1"])
    raise ValueError(f"unknown ranking metric: {metric}")


def _descending_ranks(values: dict[str, float]) -> dict[str, int]:
    return {
        method: 1 + sum(other > value for other in values.values())
        for method, value in values.items()
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=list(rows[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


def _write_sensitivity_markdown(
    path: Path, rows: list[dict[str, Any]]
) -> None:
    columns = (
        "method",
        "rater_a_exact_accuracy",
        "rater_b_exact_accuracy",
        "adjudicated_exact_accuracy",
        "rater_a_macro_f1",
        "rater_b_macro_f1",
        "adjudicated_macro_f1",
        "rater_a_cem_f1",
        "rater_b_cem_f1",
        "adjudicated_cem_f1",
    )
    lines = [
        "# Final-151 three-label sensitivity",
        "",
        "No model was rerun. Every value is recomputed from the same sealed predictions.",
        "",
    ]
    for slice_name in ("accuracy", "all", "prevalence"):
        selected = [row for row in rows if row["slice"] == slice_name]
        lines.extend(
            (
                f"## {slice_name}",
                "",
                "| " + " | ".join(columns) + " |",
                "|" + "|".join("---" for _ in columns) + "|",
            )
        )
        for row in selected:
            values = []
            for column in columns:
                value = row[column]
                values.append(f"{value:.6f}" if isinstance(value, float) else str(value))
            lines.append("| " + " | ".join(values) + " |")
        lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")


def _write_plain_markdown(path: Path, rows: list[dict[str, Any]]) -> None:
    columns = list(rows[0])
    lines = [
        "| " + " | ".join(columns) + " |",
        "|" + "|".join("---" for _ in columns) + "|",
    ]
    for row in rows:
        lines.append(
            "| "
            + " | ".join(
                f"{row[column]:.6f}"
                if isinstance(row[column], float)
                else str(row[column])
                for column in columns
            )
            + " |"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def _write_quorum_svg(path: Path, rows: list[dict[str, Any]]) -> None:
    width, height = 920, 560
    left, right, top, bottom = 80, 30, 40, 70
    plot_w = width - left - right
    plot_h = height - top - bottom
    metrics = (
        ("exact_accuracy", "#1f77b4"),
        ("macro_f1", "#d62728"),
        ("coverage", "#2ca02c"),
        ("cem_f1", "#9467bd"),
        ("false_cem_rate", "#7f7f7f"),
    )

    def x(value: float) -> float:
        return left + (value - 0.5) / 0.5 * plot_w

    def y(value: float) -> float:
        return top + (1.0 - value) * plot_h

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="460" y="24" text-anchor="middle" font-family="sans-serif" '
        'font-size="18">External atomic quorum sensitivity</text>',
    ]
    for tick in range(0, 11):
        value = tick / 10
        yy = y(value)
        lines.append(
            f'<line x1="{left}" y1="{yy:.2f}" x2="{width-right}" y2="{yy:.2f}" '
            'stroke="#e5e5e5"/>'
        )
        lines.append(
            f'<text x="{left-10}" y="{yy+4:.2f}" text-anchor="end" '
            f'font-family="sans-serif" font-size="11">{value:.1f}</text>'
        )
    for value in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        xx = x(value)
        lines.append(
            f'<line x1="{xx:.2f}" y1="{top}" x2="{xx:.2f}" y2="{height-bottom}" '
            'stroke="#f0f0f0"/>'
        )
        lines.append(
            f'<text x="{xx:.2f}" y="{height-bottom+22}" text-anchor="middle" '
            f'font-family="sans-serif" font-size="11">{value:.1f}</text>'
        )
    lines.extend(
        (
            f'<line x1="{left}" y1="{top}" x2="{left}" y2="{height-bottom}" '
            'stroke="black"/>',
            f'<line x1="{left}" y1="{height-bottom}" x2="{width-right}" '
            f'y2="{height-bottom}" stroke="black"/>',
            f'<text x="{left + plot_w/2:.2f}" y="{height-18}" text-anchor="middle" '
            'font-family="sans-serif" font-size="13">support quorum</text>',
            f'<text x="18" y="{top + plot_h/2:.2f}" text-anchor="middle" '
            'font-family="sans-serif" font-size="13" '
            f'transform="rotate(-90 18 {top + plot_h/2:.2f})">metric</text>',
        )
    )
    for index, (metric, color) in enumerate(metrics):
        points = " ".join(
            f"{x(float(row['quorum'])):.2f},{y(float(row[metric])):.2f}"
            for row in rows
        )
        lines.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="2.5" '
            f'points="{points}"/>'
        )
        for row in rows:
            lines.append(
                f'<circle cx="{x(float(row["quorum"])):.2f}" '
                f'cy="{y(float(row[metric])):.2f}" r="2.5" fill="{color}"/>'
            )
        legend_x = left + 10 + (index % 3) * 250
        legend_y = top + 18 + (index // 3) * 22
        lines.append(
            f'<line x1="{legend_x}" y1="{legend_y}" x2="{legend_x+24}" '
            f'y2="{legend_y}" stroke="{color}" stroke-width="3"/>'
        )
        lines.append(
            f'<text x="{legend_x+30}" y="{legend_y+4}" '
            f'font-family="sans-serif" font-size="12">{metric}</text>'
        )
    frozen_x = x(2 / 3)
    lines.append(
        f'<line x1="{frozen_x:.2f}" y1="{top}" x2="{frozen_x:.2f}" '
        f'y2="{height-bottom}" stroke="#111" stroke-dasharray="5,4"/>'
    )
    lines.append(
        f'<text x="{frozen_x+5:.2f}" y="{height-bottom-8}" '
        'font-family="sans-serif" font-size="11">frozen 2/3</text>'
    )
    lines.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def validate_obsolete_draft_absent(repo: Path) -> None:
    obsolete = repo / "results" / "final-151-b-main-typed-dynamic-v1.8-20260725"
    if obsolete.exists():
        raise ValueError(f"obsolete draft-label result still exists: {obsolete}")
    index = (repo / "docs" / "FINAL_RESULTS_INDEX.md").read_text(encoding="utf-8")
    if "final-151-b-main-typed-dynamic-v1.8-20260725" in index:
        raise ValueError("final result index still references the v1.8 draft-label run")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo",
        default=str(Path(__file__).resolve().parents[1]),
    )
    args = parser.parse_args()
    repo = Path(args.repo).resolve()
    external = score_external(repo / "benchmark", repo / "benchmark")
    sensitivity = build_three_label_sensitivity(repo)
    quorum = run_quorum_sweep(repo)
    validate_obsolete_draft_absent(repo)
    print(
        json.dumps(
            {
                "external_score_seal": external["score_seal_sha256"],
                "sensitivity_manifest": sensitivity["manifest_sha256"],
                "quorum_manifest": quorum["manifest_sha256"],
                "obsolete_draft_absent": True,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
