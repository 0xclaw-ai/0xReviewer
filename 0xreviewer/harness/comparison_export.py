"""Export immutable prediction artifacts and a horizontal development comparison."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import shutil

from ..bench.annotation import load_completed_annotations
from .experiment import sha256_file
from .metrics import MetricsReport
from ..schema import ResultRow


_EXTERNAL_PROTOCOLS = {
    "agent_as_judge_full_repository": {
        "upstream_repository": "https://github.com/metauto-ai/agent-as-a-judge",
        "upstream_commit": "43c2fa7b84ef0c1522e8250576e6798bace29dd0",
        "upstream_license": "MIT",
        "paper": "https://arxiv.org/abs/2410.10934",
        "adaptation": "claim plan, repository evidence collection, final requirement judgment",
        "native_task_reproduction": False,
    },
    "codevisionary_full_repository": {
        "upstream_repository": "https://github.com/Eshe0922/CodeVisionary",
        "upstream_commit": "cd74e5f0ac4cb70d32ff2d95465d0dd508033d8f",
        "upstream_license": "MIT",
        "paper": "https://arxiv.org/abs/2504.13472",
        "adaptation": "requirement decomposition, repository evidence, three independent judges, consensus",
        "native_task_reproduction": False,
    },
}


def export_comparison(
    *,
    entries: tuple[str, ...],
    labels_path: str | Path,
    out_dir: str | Path,
) -> tuple[Path, Path, Path]:
    """Copy run artifacts and compute one table directly from prediction JSONL files."""
    out = Path(out_dir)
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"refusing to overwrite non-empty results directory: {out}")
    out.mkdir(parents=True, exist_ok=True)
    labels_source = Path(labels_path)
    labels = load_completed_annotations(labels_source)
    label_by_claim = {item.claim_id: item.verdict.value for item in labels}
    methods_dir = out / "methods"
    rows: list[dict[str, object]] = []
    correctness_by_method: dict[str, dict[str, bool]] = {}
    artifact_hashes: dict[str, str] = {}

    for raw in entries:
        name, run_dir_raw, judge_id, verdict_source, calls_per_claim, repo_access = _entry(raw)
        run_dir = Path(run_dir_raw)
        manifest = _manifest_path(run_dir)
        if manifest is None:
            raise ValueError(f"incomplete run entry {name!r}: {run_dir}")
        canonical_split = _manifest_split(manifest)
        predictions = run_dir / f"{canonical_split}__{judge_id}.jsonl"
        metrics_path = run_dir / f"{canonical_split}__{judge_id}.metrics.json"
        if not predictions.is_file() or not metrics_path.is_file():
            raise ValueError(f"incomplete run entry {name!r}: {run_dir}")
        prediction_rows = [
            ResultRow.from_jsonl(line)
            for line in predictions.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if {item.claim_id for item in prediction_rows} != set(label_by_claim):
            raise ValueError(f"prediction/label claim mismatch for {name!r}")
        metrics = MetricsReport.model_validate_json(metrics_path.read_text(encoding="utf-8"))
        exact_count = sum(
            item.verdict.value == label_by_claim[item.claim_id] for item in prediction_rows
        )
        if name in correctness_by_method:
            raise ValueError(f"duplicate comparison method name: {name!r}")
        correctness_by_method[name] = {
            item.claim_id: item.verdict.value == label_by_claim[item.claim_id]
            for item in prediction_rows
        }
        multiclass = _multiclass_metrics(prediction_rows, label_by_claim)
        exact_ci = _wilson_interval(exact_count, len(prediction_rows))
        cem_recall_ci = _wilson_interval(
            metrics.strict_cem.tp,
            metrics.strict_cem.tp + metrics.strict_cem.fn,
        )
        method_dir = methods_dir / _slug(name)
        method_dir.mkdir(parents=True, exist_ok=True)
        copied = {
            "predictions.jsonl": predictions,
            "metrics.json": metrics_path,
            "manifest.json": manifest,
        }
        for target_name, source in copied.items():
            target = method_dir / target_name
            shutil.copy2(source, target)
            artifact_hashes[target.relative_to(out).as_posix()] = sha256_file(target)
        rows.append(
            {
                "method": name,
                "judge_id": judge_id,
                "repo_access": repo_access,
                "verdict_source": verdict_source,
                "api_calls_per_claim": calls_per_claim,
                "n": len(prediction_rows),
                "exact_correct": exact_count,
                "exact_accuracy": exact_count / len(prediction_rows),
                "exact_ci95_low": exact_ci[0],
                "exact_ci95_high": exact_ci[1],
                "balanced_accuracy": multiclass["balanced_accuracy"],
                "macro_f1": multiclass["macro_f1"],
                "strict_cem_precision": metrics.strict_cem.precision,
                "strict_cem_recall": metrics.strict_cem.recall,
                "strict_cem_recall_ci95_low": cem_recall_ci[0],
                "strict_cem_recall_ci95_high": cem_recall_ci[1],
                "strict_cem_f1": metrics.strict_cem.f1,
                "false_cem": metrics.strict_cem.fp,
                "inclusive_cem_f1": metrics.inclusive_cem.f1,
                "inc_rate": metrics.inc_rate,
                "predictions_sha256": sha256_file(predictions),
            }
        )

    csv_path = out / "comparison.csv"
    json_path = out / "comparison.json"
    md_path = out / "comparison.md"
    pairwise_path = out / "pairwise_exact_mcnemar.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    json_path.write_text(
        json.dumps(
            {
                "evaluation_status": "posthoc_single_rater_development",
                "formal_gold": False,
                "publication_eligible": False,
                "labels_sha256": sha256_file(labels_source),
                "external_protocols": _selected_external_protocols(rows),
                "methods": rows,
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    md_path.write_text(_markdown(rows), encoding="utf-8")
    pairwise = _pairwise_exact(correctness_by_method)
    with pairwise_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(pairwise[0]))
        writer.writeheader()
        writer.writerows(pairwise)
    for path in (csv_path, json_path, md_path, pairwise_path):
        artifact_hashes[path.relative_to(out).as_posix()] = sha256_file(path)
    artifact_manifest = {
        "schema_version": "development-comparison-v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "evaluation_status": "posthoc_single_rater_development",
        "formal_gold": False,
        "publication_eligible": False,
        "labels_path": str(labels_source),
        "labels_sha256": sha256_file(labels_source),
        "external_protocols": _selected_external_protocols(rows),
        "artifact_sha256": dict(sorted(artifact_hashes.items())),
    }
    (out / "artifact_manifest.json").write_text(
        json.dumps(artifact_manifest, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return csv_path, json_path, md_path


def _entry(raw: str) -> tuple[str, str, str, str, str, str]:
    parts = raw.split("::")
    if len(parts) != 6 or not all(parts):
        raise ValueError(
            "entry must be NAME::RUN_DIR::JUDGE_ID::VERDICT_SOURCE::CALLS::REPO_ACCESS"
        )
    return tuple(parts)  # type: ignore[return-value]


def _selected_external_protocols(
    rows: list[dict[str, object]],
) -> dict[str, dict[str, object]]:
    judge_ids = {str(row["judge_id"]) for row in rows}
    return {
        judge_id: metadata
        for judge_id, metadata in _EXTERNAL_PROTOCOLS.items()
        if judge_id in judge_ids
    }


def _multiclass_metrics(
    prediction_rows: list[ResultRow],
    label_by_claim: dict[str, str],
) -> dict[str, float]:
    """Compute macro metrics over classes observed in gold, including INC predictions as misses."""
    predicted = {row.claim_id: row.verdict.value for row in prediction_rows}
    classes = sorted(set(label_by_claim.values()))
    recalls: list[float] = []
    f1s: list[float] = []
    for label in classes:
        tp = sum(
            gold == label and predicted[claim_id] == label
            for claim_id, gold in label_by_claim.items()
        )
        fp = sum(
            gold != label and predicted[claim_id] == label
            for claim_id, gold in label_by_claim.items()
        )
        fn = sum(
            gold == label and predicted[claim_id] != label
            for claim_id, gold in label_by_claim.items()
        )
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        recalls.append(recall)
        f1s.append(f1)
    return {
        "balanced_accuracy": sum(recalls) / len(recalls) if recalls else 0.0,
        "macro_f1": sum(f1s) / len(f1s) if f1s else 0.0,
    }


def _wilson_interval(successes: int, total: int, *, z: float = 1.959963984540054) -> tuple[float, float]:
    """Return a two-sided Wilson score interval for a binomial proportion."""
    if total <= 0:
        return 0.0, 0.0
    proportion = successes / total
    z_squared = z * z
    denominator = 1 + z_squared / total
    center = (proportion + z_squared / (2 * total)) / denominator
    margin = z * math.sqrt(
        proportion * (1 - proportion) / total + z_squared / (4 * total * total)
    ) / denominator
    return max(0.0, center - margin), min(1.0, center + margin)


def _pairwise_exact(
    correctness_by_method: dict[str, dict[str, bool]],
) -> list[dict[str, object]]:
    """Build paired win/loss counts and exact two-sided McNemar p-values."""
    results: list[dict[str, object]] = []
    names = list(correctness_by_method)
    for left_index, left_name in enumerate(names):
        left = correctness_by_method[left_name]
        for right_name in names[left_index + 1 :]:
            right = correctness_by_method[right_name]
            if set(left) != set(right):
                raise ValueError("pairwise comparison claim ids do not match")
            left_only = sum(left[key] and not right[key] for key in left)
            right_only = sum(right[key] and not left[key] for key in left)
            both = sum(left[key] and right[key] for key in left)
            neither = len(left) - left_only - right_only - both
            results.append(
                {
                    "method_a": left_name,
                    "method_b": right_name,
                    "a_only_correct": left_only,
                    "b_only_correct": right_only,
                    "both_correct": both,
                    "neither_correct": neither,
                    "accuracy_difference_a_minus_b": (left_only - right_only) / len(left),
                    "exact_mcnemar_p": _exact_mcnemar_p(left_only, right_only),
                }
            )
    if not results:
        raise ValueError("comparison requires at least two methods for paired analysis")
    return results


def _exact_mcnemar_p(left_only: int, right_only: int) -> float:
    discordant = left_only + right_only
    if discordant == 0:
        return 1.0
    tail = sum(
        math.comb(discordant, value)
        for value in range(min(left_only, right_only) + 1)
    ) / (2**discordant)
    return min(1.0, 2 * tail)


def _manifest_path(run_dir: Path) -> Path | None:
    for name in ("run_manifest.json", "replay_manifest.json"):
        candidate = run_dir / name
        if candidate.is_file():
            return candidate
    return None


def _manifest_split(manifest: Path) -> str:
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    split = payload.get("canonical_split")
    return split if isinstance(split, str) and split else "test"


def _slug(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", value.casefold()).strip("-")
    return slug or hashlib.sha256(value.encode("utf-8")).hexdigest()[:12]


def _markdown(rows: list[dict[str, object]]) -> str:
    lines = [
        "| Method | Repo | Verdict | Calls/claim | Exact (95% Wilson CI) | Balanced | Macro F1 | CEM P | CEM R (95% Wilson CI) | CEM F1 | False CEM | Inclusive F1 | INC |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {method} | {repo_access} | {verdict_source} | {api_calls_per_claim} | "
            "{exact_accuracy:.3f} ({exact_correct}/{n}; {exact_ci95_low:.3f}-{exact_ci95_high:.3f}) | {balanced_accuracy:.3f} | "
            "{macro_f1:.3f} | {strict_cem_precision:.3f} | "
            "{strict_cem_recall:.3f} ({strict_cem_recall_ci95_low:.3f}-{strict_cem_recall_ci95_high:.3f}) | {strict_cem_f1:.3f} | {false_cem} | "
            "{inclusive_cem_f1:.3f} | {inc_rate:.3f} |".format(**row)
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entry", action="append", default=[])
    parser.add_argument("--labels-md", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args(argv)
    if not args.entry:
        parser.error("at least one --entry is required")
    csv_path, json_path, md_path = export_comparison(
        entries=tuple(args.entry),
        labels_path=args.labels_md,
        out_dir=args.out_dir,
    )
    print(
        json.dumps(
            {"csv": str(csv_path), "json": str(json_path), "markdown": str(md_path)},
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
