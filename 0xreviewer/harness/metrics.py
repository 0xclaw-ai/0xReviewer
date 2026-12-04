"""Metrics for benchmark runs against human labels."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from ..bench.real_labeled import RealLabeledRecord
from ..eg.dynamic import parse_dynamic_diagnostic_detail
from ..rubric import ClaimLabel
from ..schema import ResultRow, Verdict


class BinaryMetrics(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    tp: int = 0
    fp: int = 0
    tn: int = 0
    fn: int = 0
    precision: float = 0.0
    recall: float = 0.0
    f1: float = 0.0


class SourceBreakdown(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    total: int = 0
    gold_counts: dict[str, int] = Field(default_factory=dict)
    pred_counts: dict[str, int] = Field(default_factory=dict)


class DynamicCoverageBreakdown(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    total_rows: int = 0
    execution_covered_rows: int = 0
    sandbox_prepared_rows: int = 0
    instrumentation_active_rows: int = 0
    completed_trace_rows: int = 0
    inc_rows: int = 0
    row_reason_counts: dict[str, int] = Field(default_factory=dict)
    inc_reason_counts: dict[str, int] = Field(default_factory=dict)
    candidate_reason_counts: dict[str, int] = Field(default_factory=dict)
    verdict_counts_by_reason: dict[str, dict[str, int]] = Field(default_factory=dict)


class MetricsReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    total_claims: int
    emitted_rows: int
    repo_available: int | None = None
    inc_count: int
    inc_rate: float
    confusion: dict[str, dict[str, int]]
    strict_cem: BinaryMetrics
    inclusive_cem: BinaryMetrics
    by_source: dict[str, SourceBreakdown] = Field(default_factory=dict)
    dynamic_coverage: DynamicCoverageBreakdown | None = None


def compute_metrics(
    rows: Iterable[ResultRow],
    labels: Iterable[ClaimLabel],
    *,
    records: Iterable[RealLabeledRecord] | None = None,
    repo_status_by_submission: dict[str, str] | None = None,
) -> MetricsReport:
    """Score one judge's rows against human labels."""
    row_list = list(rows)
    label_by_claim = {label.claim_id: label for label in labels}
    row_by_claim = {row.claim_id: row for row in row_list}
    source_by_claim = {record.claim.id: record.source for record in records or ()}

    confusion = {gold.value: {pred.value: 0 for pred in Verdict} for gold in Verdict}
    for claim_id, label in label_by_claim.items():
        pred = row_by_claim.get(claim_id).verdict if claim_id in row_by_claim else Verdict.INC
        confusion[label.verdict.value][pred.value] += 1

    inc_count = sum(1 for label in label_by_claim if _pred(row_by_claim, label) is Verdict.INC)
    total = len(label_by_claim)
    repo_available = (
        sum(1 for status in repo_status_by_submission.values() if status == "available")
        if repo_status_by_submission is not None
        else None
    )
    return MetricsReport(
        total_claims=total,
        emitted_rows=len(row_list),
        repo_available=repo_available,
        inc_count=inc_count,
        inc_rate=inc_count / total if total else 0.0,
        confusion=confusion,
        strict_cem=_binary(label_by_claim, row_by_claim, positives={Verdict.CEM}),
        inclusive_cem=_binary(label_by_claim, row_by_claim, positives={Verdict.CEM, Verdict.PART}),
        by_source=_by_source(label_by_claim, row_by_claim, source_by_claim),
        dynamic_coverage=_dynamic_coverage(row_list),
    )


def _pred(row_by_claim: dict[str, ResultRow], claim_id: str) -> Verdict:
    return row_by_claim.get(claim_id).verdict if claim_id in row_by_claim else Verdict.INC


def _binary(
    labels: dict[str, ClaimLabel],
    rows: dict[str, ResultRow],
    *,
    positives: set[Verdict],
) -> BinaryMetrics:
    tp = fp = tn = fn = 0
    for claim_id, label in labels.items():
        gold_pos = label.verdict in positives
        pred_pos = _pred(rows, claim_id) in positives
        if gold_pos and pred_pos:
            tp += 1
        elif not gold_pos and pred_pos:
            fp += 1
        elif not gold_pos and not pred_pos:
            tn += 1
        else:
            fn += 1
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return BinaryMetrics(tp=tp, fp=fp, tn=tn, fn=fn, precision=precision, recall=recall, f1=f1)


def _by_source(
    labels: dict[str, ClaimLabel],
    rows: dict[str, ResultRow],
    source_by_claim: dict[str, str],
) -> dict[str, SourceBreakdown]:
    sources: dict[str, dict[str, Counter]] = {}
    for claim_id, label in labels.items():
        source = source_by_claim.get(claim_id, "unknown")
        source_counts = sources.setdefault(source, {"gold": Counter(), "pred": Counter()})
        source_counts["gold"][label.verdict.value] += 1
        source_counts["pred"][_pred(rows, claim_id).value] += 1
    return {
        source: SourceBreakdown(
            total=sum(counts["gold"].values()),
            gold_counts=dict(sorted(counts["gold"].items())),
            pred_counts=dict(sorted(counts["pred"].items())),
        )
        for source, counts in sorted(sources.items())
    }


def _dynamic_coverage(rows: list[ResultRow]) -> DynamicCoverageBreakdown | None:
    dynamic_rows = [
        row
        for row in rows
        if row.rung in {"dynamic", "agentic-dynamic"}
    ]
    if not dynamic_rows:
        return None

    row_reason_counts: Counter[str] = Counter()
    inc_reason_counts: Counter[str] = Counter()
    candidate_reason_counts: Counter[str] = Counter()
    verdict_counts: dict[str, Counter[str]] = {}
    execution_covered = 0
    sandbox_prepared = 0
    instrumentation_active = 0
    completed_trace = 0

    for row in dynamic_rows:
        diagnostics = _diagnostics(row)
        row_reason = _row_reason(row, diagnostics)
        row_diagnostic = next(
            (item for item in diagnostics if item.get("scope") == "row"),
            diagnostics[0] if diagnostics else {},
        )
        row_reason_counts[row_reason] += 1
        if row.verdict is Verdict.INC:
            inc_reason_counts[row_reason] += 1
        verdict_counts.setdefault(row_reason, Counter())[row.verdict.value] += 1

        steps = row_diagnostic.get("steps")
        if isinstance(steps, list) and any(
            isinstance(step, dict)
            and step.get("stage") in {"python_install", "install"}
            and step.get("exit_code") == 0
            for step in steps
        ):
            sandbox_prepared += 1
        if row_diagnostic.get("instrumentation_active") is True:
            instrumentation_active += 1
        if row_diagnostic.get("trace_status") == "completed":
            completed_trace += 1

        if (
            row_reason in {"observed_call", "completed_no_call", "sandbox_runnable"}
            or row_diagnostic.get("trace_status") == "completed"
        ):
            execution_covered += 1

        for diagnostic in diagnostics:
            if diagnostic.get("scope") != "candidate":
                continue
            reason = diagnostic.get("reason")
            if isinstance(reason, str):
                candidate_reason_counts[reason] += 1

    return DynamicCoverageBreakdown(
        total_rows=len(dynamic_rows),
        execution_covered_rows=execution_covered,
        sandbox_prepared_rows=sandbox_prepared,
        instrumentation_active_rows=instrumentation_active,
        completed_trace_rows=completed_trace,
        inc_rows=sum(1 for row in dynamic_rows if row.verdict is Verdict.INC),
        row_reason_counts=dict(sorted(row_reason_counts.items())),
        inc_reason_counts=dict(sorted(inc_reason_counts.items())),
        candidate_reason_counts=dict(sorted(candidate_reason_counts.items())),
        verdict_counts_by_reason={
            reason: dict(sorted(counts.items()))
            for reason, counts in sorted(verdict_counts.items())
        },
    )


def _diagnostics(row: ResultRow) -> list[dict[str, Any]]:
    diagnostics: list[dict[str, Any]] = []
    for evidence in row.evidence:
        parsed = parse_dynamic_diagnostic_detail(evidence.detail)
        if parsed is not None:
            diagnostics.append(parsed)
    return diagnostics


def _row_reason(row: ResultRow, diagnostics: list[dict[str, Any]]) -> str:
    for diagnostic in diagnostics:
        if diagnostic.get("scope") == "row" and isinstance(diagnostic.get("reason"), str):
            return diagnostic["reason"]
    for diagnostic in diagnostics:
        if isinstance(diagnostic.get("reason"), str):
            return diagnostic["reason"]
    if row.verdict is Verdict.SUP:
        return "observed_call"
    if row.verdict is Verdict.CEM:
        return "completed_no_call"
    return "unknown"
