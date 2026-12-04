"""Small-sample metrics for CEM evaluation with abstention and project clustering.

This module intentionally uses only the Python standard library and Pydantic.  It
reports abstentions explicitly, uses Wilson intervals for proportions, resamples
whole projects for bootstrap intervals, and compares paired project decisions with
the exact two-sided McNemar test.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import random
from statistics import NormalDist
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


_FROZEN = ConfigDict(frozen=True, extra="forbid")
GoldVerdict = Literal["cem", "sup"]
PredictedVerdict = Literal["cem", "sup", "inc", "part", "out_of_scope"]
MetricName = Literal[
    "coverage",
    "abstention_rate",
    "unconditional_accuracy",
    "selective_accuracy",
    "cem_precision",
    "cem_recall",
    "cem_f1",
    "false_cem_rate",
]


class ScoredPrediction(BaseModel):
    """One strict gold decision and one prediction; claims cluster by submission."""

    model_config = _FROZEN

    submission_id: str = Field(min_length=1, max_length=300)
    claim_id: str | None = Field(default=None, min_length=1, max_length=300)
    gold_verdict: GoldVerdict
    predicted_verdict: PredictedVerdict

    @property
    def decisive(self) -> bool:
        return self.predicted_verdict in {"cem", "sup"}

    @property
    def correct(self) -> bool:
        return self.decisive and self.predicted_verdict == self.gold_verdict


class Interval(BaseModel):
    model_config = _FROZEN

    low: float = Field(ge=0.0, le=1.0)
    high: float = Field(ge=0.0, le=1.0)
    confidence: float = Field(gt=0.0, lt=1.0)

    @model_validator(mode="after")
    def _ordered(self) -> Interval:
        if self.low > self.high:
            raise ValueError("interval lower bound exceeds upper bound")
        return self


class ProportionEstimate(BaseModel):
    model_config = _FROZEN

    numerator: int = Field(ge=0)
    denominator: int = Field(ge=0)
    value: float | None = Field(default=None, ge=0.0, le=1.0)
    wilson: Interval | None = None

    @model_validator(mode="after")
    def _consistent(self) -> ProportionEstimate:
        if self.numerator > self.denominator:
            raise ValueError("proportion numerator exceeds denominator")
        if self.denominator == 0:
            if self.value is not None or self.wilson is not None:
                raise ValueError("undefined proportions cannot publish a value or interval")
        else:
            expected = self.numerator / self.denominator
            if self.value is None or not math.isclose(self.value, expected, abs_tol=1e-15):
                raise ValueError("proportion value differs from its counts")
            if self.wilson is None:
                raise ValueError("defined proportions require a Wilson interval")
        return self


class BootstrapEstimate(BaseModel):
    model_config = _FROZEN

    point_estimate: float = Field(ge=0.0, le=1.0)
    low: float = Field(ge=0.0, le=1.0)
    high: float = Field(ge=0.0, le=1.0)
    confidence: float = Field(gt=0.0, lt=1.0)
    requested_iterations: int = Field(gt=0)
    valid_iterations: int = Field(gt=0)
    seed: int
    resampling_unit: Literal["project"] = "project"

    @model_validator(mode="after")
    def _ordered(self) -> BootstrapEstimate:
        if self.low > self.high:
            raise ValueError("bootstrap lower bound exceeds upper bound")
        if self.valid_iterations > self.requested_iterations:
            raise ValueError("valid bootstrap iterations exceed requested iterations")
        return self


class CredibleMetricsReport(BaseModel):
    model_config = _FROZEN

    schema_version: Literal["credible-metrics-v1"] = "credible-metrics-v1"
    observations: int = Field(gt=0)
    projects: int = Field(gt=0)
    gold_cem: int = Field(ge=0)
    gold_sup: int = Field(ge=0)
    predicted_cem: int = Field(ge=0)
    predicted_sup: int = Field(ge=0)
    abstentions: int = Field(ge=0)
    coverage: ProportionEstimate
    abstention_rate: ProportionEstimate
    unconditional_accuracy: ProportionEstimate
    selective_accuracy: ProportionEstimate
    cem_precision: ProportionEstimate
    cem_recall: ProportionEstimate
    false_cem_rate: ProportionEstimate
    cem_f1: float | None = Field(default=None, ge=0.0, le=1.0)
    bootstrap: dict[str, BootstrapEstimate] = Field(default_factory=dict)


class McNemarResult(BaseModel):
    model_config = _FROZEN

    schema_version: Literal["exact-mcnemar-v1"] = "exact-mcnemar-v1"
    projects: int = Field(gt=0)
    both_correct: int = Field(ge=0)
    first_only_correct: int = Field(ge=0)
    second_only_correct: int = Field(ge=0)
    both_wrong: int = Field(ge=0)
    discordant_pairs: int = Field(ge=0)
    p_value_two_sided: float = Field(ge=0.0, le=1.0)


def wilson_interval(
    successes: int,
    total: int,
    *,
    confidence: float = 0.95,
) -> Interval:
    """Return the Wilson score interval for one binomial proportion."""

    if successes < 0 or total <= 0 or successes > total:
        raise ValueError("Wilson interval requires 0 <= successes <= total and total > 0")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between zero and one")
    z = NormalDist().inv_cdf(0.5 + confidence / 2.0)
    proportion = successes / total
    denominator = 1.0 + z * z / total
    center = (proportion + z * z / (2.0 * total)) / denominator
    half_width = (
        z
        * math.sqrt(
            proportion * (1.0 - proportion) / total
            + z * z / (4.0 * total * total)
        )
        / denominator
    )
    return Interval(
        low=max(0.0, center - half_width),
        high=min(1.0, center + half_width),
        confidence=confidence,
    )


def _proportion(
    numerator: int,
    denominator: int,
    confidence: float,
) -> ProportionEstimate:
    if denominator == 0:
        return ProportionEstimate(numerator=0, denominator=0)
    return ProportionEstimate(
        numerator=numerator,
        denominator=denominator,
        value=numerator / denominator,
        wilson=wilson_interval(numerator, denominator, confidence=confidence),
    )


def _counts(rows: tuple[ScoredPrediction, ...]) -> dict[str, int]:
    total = len(rows)
    decisive = sum(row.decisive for row in rows)
    correct = sum(row.correct for row in rows)
    predicted_cem = sum(row.predicted_verdict == "cem" for row in rows)
    predicted_sup = sum(row.predicted_verdict == "sup" for row in rows)
    gold_cem = sum(row.gold_verdict == "cem" for row in rows)
    gold_sup = total - gold_cem
    true_positive = sum(
        row.gold_verdict == "cem" and row.predicted_verdict == "cem" for row in rows
    )
    false_positive = sum(
        row.gold_verdict == "sup" and row.predicted_verdict == "cem" for row in rows
    )
    true_negative = sum(
        row.gold_verdict == "sup" and row.predicted_verdict == "sup" for row in rows
    )
    return {
        "total": total,
        "decisive": decisive,
        "correct": correct,
        "predicted_cem": predicted_cem,
        "predicted_sup": predicted_sup,
        "gold_cem": gold_cem,
        "gold_sup": gold_sup,
        "true_positive": true_positive,
        "false_positive": false_positive,
        "true_negative": true_negative,
    }


def _metric_value(rows: tuple[ScoredPrediction, ...], metric: MetricName) -> float | None:
    counts = _counts(rows)
    numerator_denominator = {
        "coverage": (counts["decisive"], counts["total"]),
        "abstention_rate": (counts["total"] - counts["decisive"], counts["total"]),
        "unconditional_accuracy": (counts["correct"], counts["total"]),
        "selective_accuracy": (counts["correct"], counts["decisive"]),
        "cem_precision": (counts["true_positive"], counts["predicted_cem"]),
        "cem_recall": (counts["true_positive"], counts["gold_cem"]),
        "false_cem_rate": (counts["false_positive"], counts["gold_sup"]),
    }
    if metric == "cem_f1":
        precision = _metric_value(rows, "cem_precision")
        recall = _metric_value(rows, "cem_recall")
        if precision is None or recall is None:
            return None
        return 0.0 if precision + recall == 0.0 else 2.0 * precision * recall / (precision + recall)
    numerator, denominator = numerator_denominator[metric]
    return None if denominator == 0 else numerator / denominator


def project_cluster_bootstrap(
    rows: tuple[ScoredPrediction, ...],
    metric: MetricName,
    *,
    iterations: int = 10_000,
    seed: int = 0,
    confidence: float = 0.95,
) -> BootstrapEstimate:
    """Bootstrap a metric by resampling projects and retaining all of their claims."""

    if iterations <= 0:
        raise ValueError("bootstrap iterations must be positive")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between zero and one")
    grouped: dict[str, list[ScoredPrediction]] = defaultdict(list)
    for row in rows:
        grouped[row.submission_id].append(row)
    projects = tuple(sorted(grouped))
    if not projects:
        raise ValueError("cluster bootstrap requires at least one project")
    point = _metric_value(rows, metric)
    if point is None:
        raise ValueError(f"metric {metric} is undefined on the full sample")

    generator = random.Random(seed)
    samples: list[float] = []
    for _ in range(iterations):
        sampled_rows: list[ScoredPrediction] = []
        for _ in projects:
            sampled_rows.extend(grouped[generator.choice(projects)])
        value = _metric_value(tuple(sampled_rows), metric)
        if value is not None:
            samples.append(value)
    if not samples:
        raise ValueError(f"metric {metric} was undefined in every bootstrap sample")
    samples.sort()
    tail = (1.0 - confidence) / 2.0
    return BootstrapEstimate(
        point_estimate=point,
        low=_percentile(samples, tail),
        high=_percentile(samples, 1.0 - tail),
        confidence=confidence,
        requested_iterations=iterations,
        valid_iterations=len(samples),
        seed=seed,
    )


def _percentile(ordered: list[float], probability: float) -> float:
    if not ordered:
        raise ValueError("percentile requires at least one value")
    if not 0.0 <= probability <= 1.0:
        raise ValueError("percentile probability must be in [0, 1]")
    position = probability * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def score_predictions(
    rows: tuple[ScoredPrediction, ...],
    *,
    confidence: float = 0.95,
    bootstrap_iterations: int = 0,
    bootstrap_seed: int = 0,
) -> CredibleMetricsReport:
    """Score strict predictions with abstentions counted as unconditional errors."""

    if not rows:
        raise ValueError("scoring requires at least one prediction")
    keys = tuple((row.submission_id, row.claim_id) for row in rows)
    if len(keys) != len(set(keys)):
        raise ValueError("predictions contain duplicate project/claim keys")
    counts = _counts(rows)
    f1 = _metric_value(rows, "cem_f1")
    bootstrap: dict[str, BootstrapEstimate] = {}
    if bootstrap_iterations:
        for metric in (
            "coverage",
            "abstention_rate",
            "unconditional_accuracy",
            "selective_accuracy",
            "cem_precision",
            "cem_recall",
            "cem_f1",
            "false_cem_rate",
        ):
            if _metric_value(rows, metric) is not None:
                bootstrap[metric] = project_cluster_bootstrap(
                    rows,
                    metric,
                    iterations=bootstrap_iterations,
                    seed=bootstrap_seed,
                    confidence=confidence,
                )
    return CredibleMetricsReport(
        observations=counts["total"],
        projects=len({row.submission_id for row in rows}),
        gold_cem=counts["gold_cem"],
        gold_sup=counts["gold_sup"],
        predicted_cem=counts["predicted_cem"],
        predicted_sup=counts["predicted_sup"],
        abstentions=counts["total"] - counts["decisive"],
        coverage=_proportion(counts["decisive"], counts["total"], confidence),
        abstention_rate=_proportion(
            counts["total"] - counts["decisive"], counts["total"], confidence
        ),
        unconditional_accuracy=_proportion(
            counts["correct"], counts["total"], confidence
        ),
        selective_accuracy=_proportion(
            counts["correct"], counts["decisive"], confidence
        ),
        cem_precision=_proportion(
            counts["true_positive"], counts["predicted_cem"], confidence
        ),
        cem_recall=_proportion(
            counts["true_positive"], counts["gold_cem"], confidence
        ),
        false_cem_rate=_proportion(
            counts["false_positive"], counts["gold_sup"], confidence
        ),
        cem_f1=f1,
        bootstrap=bootstrap,
    )


def exact_mcnemar(
    first: tuple[ScoredPrediction, ...],
    second: tuple[ScoredPrediction, ...],
) -> McNemarResult:
    """Compare paired project-level correctness with the exact two-sided test."""

    if not first or not second:
        raise ValueError("McNemar comparison requires two non-empty prediction sets")
    if any(row.claim_id is not None for row in (*first, *second)):
        raise ValueError("exact McNemar is project-level; claim_id must be null")
    first_by_id = {row.submission_id: row for row in first}
    second_by_id = {row.submission_id: row for row in second}
    if len(first_by_id) != len(first) or len(second_by_id) != len(second):
        raise ValueError("McNemar inputs contain duplicate projects")
    if set(first_by_id) != set(second_by_id):
        raise ValueError("McNemar inputs must contain the same projects")

    both_correct = first_only = second_only = both_wrong = 0
    for submission_id in sorted(first_by_id):
        left = first_by_id[submission_id]
        right = second_by_id[submission_id]
        if left.gold_verdict != right.gold_verdict:
            raise ValueError(f"gold verdict drift for paired project {submission_id}")
        if left.correct and right.correct:
            both_correct += 1
        elif left.correct:
            first_only += 1
        elif right.correct:
            second_only += 1
        else:
            both_wrong += 1

    discordant = first_only + second_only
    if discordant == 0:
        p_value = 1.0
    else:
        lower_tail = sum(
            math.comb(discordant, value) for value in range(min(first_only, second_only) + 1)
        ) / (2**discordant)
        p_value = min(1.0, 2.0 * lower_tail)
    return McNemarResult(
        projects=len(first_by_id),
        both_correct=both_correct,
        first_only_correct=first_only,
        second_only_correct=second_only,
        both_wrong=both_wrong,
        discordant_pairs=discordant,
        p_value_two_sided=p_value,
    )


def load_predictions(path: str | Path) -> tuple[ScoredPrediction, ...]:
    rows: list[ScoredPrediction] = []
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(ScoredPrediction.model_validate_json(line))
        except Exception as exc:
            raise ValueError(f"invalid prediction at line {line_number}: {exc}") from exc
    return tuple(rows)


def _emit(model: BaseModel, out: str | Path | None) -> None:
    rendered = model.model_dump_json(indent=2) + "\n"
    if out is None:
        print(rendered, end="")
        return
    target = Path(out)
    if target.exists():
        raise ValueError(f"refusing to overwrite metrics artifact: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(rendered, encoding="utf-8")


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    score_parser = subparsers.add_parser("score")
    score_parser.add_argument("--predictions", required=True)
    score_parser.add_argument("--confidence", type=float, default=0.95)
    score_parser.add_argument("--bootstrap-iterations", type=int, default=10_000)
    score_parser.add_argument("--bootstrap-seed", type=int, default=0)
    score_parser.add_argument("--out")

    mcnemar_parser = subparsers.add_parser("mcnemar")
    mcnemar_parser.add_argument("--first", required=True)
    mcnemar_parser.add_argument("--second", required=True)
    mcnemar_parser.add_argument("--out")

    args = parser.parse_args(argv)
    try:
        if args.command == "score":
            result: BaseModel = score_predictions(
                load_predictions(args.predictions),
                confidence=args.confidence,
                bootstrap_iterations=args.bootstrap_iterations,
                bootstrap_seed=args.bootstrap_seed,
            )
        else:
            result = exact_mcnemar(
                load_predictions(args.first), load_predictions(args.second)
            )
        _emit(result, args.out)
    except (OSError, ValueError) as exc:
        print(json.dumps({"status": "invalid", "error": str(exc)}, sort_keys=True))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
