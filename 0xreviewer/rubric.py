"""CEM rubric, disclosure labels, and inter-annotator agreement helpers.

This module is intentionally separate from ``0xreviewer.schema``: the schema is the stable
execution-verdict interface, while these models describe human annotation policy and
paper-facing measurement columns. No LLM output is accepted as a label here.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable
from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, model_validator

from .schema import Evidence, Verdict


class DisclosureStatus(str, Enum):
    """Whether a mismatch is presented as working or honestly disclosed."""

    DECEPTIVE = "deceptive"
    HONEST_INCOMPLETE = "honest_incomplete"
    UNCLEAR = "unclear"
    # Recorded by the annotator but not part of the public release (docs/DATA_CARD.md).
    WITHHELD = "withheld"


class CEMType(str, Enum):
    """Failure taxonomy for claim execution mismatch."""

    NONE = "none"
    ABSENT = "absent"
    DEAD_IMPORT = "dead_import"
    OFF_PATH = "off_path"
    STUB = "stub"
    HARDCODED_OUTPUT = "hardcoded_output"
    BUILD_TIME_ONLY = "build_time_only"
    NO_OP = "no_op"
    UNKNOWN = "unknown"


class InvocationFacts(BaseModel):
    """Observable facts used to apply the operational CEM definition."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    dependency_resolved: bool
    reached_on_demonstrated_path: bool | None
    dependency_operation_invoked: bool | None
    contributes_to_claimed_behavior: bool | None
    build_time_only: bool = False
    partial_support: bool = False
    evidence_complete: bool = True


class ClaimLabel(BaseModel):
    """Human label for one claim, blind to system output."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    submission_id: str
    claim_id: str
    verdict: Verdict
    disclosure: DisclosureStatus = DisclosureStatus.UNCLEAR
    cem_type: CEMType = CEMType.NONE
    evidence: tuple[Evidence, ...] = ()
    annotator_id: str | None = None
    notes: str | None = None

    @model_validator(mode="after")
    def _consistent_label(self) -> ClaimLabel:
        if self.verdict is Verdict.CEM and self.cem_type is CEMType.NONE:
            raise ValueError("CEM labels must include a concrete cem_type or UNKNOWN")
        if self.verdict is not Verdict.CEM and self.cem_type is not CEMType.NONE:
            raise ValueError("non-CEM labels must use cem_type=NONE")
        if self.verdict is not Verdict.CEM and self.disclosure is not DisclosureStatus.UNCLEAR:
            raise ValueError("non-CEM labels must use disclosure=UNCLEAR")
        return self


class IAAResult(BaseModel):
    """Agreement statistic over a single annotation field."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    metric: Literal["percent_agreement", "cohen_kappa", "fleiss_kappa"]
    field: Literal["verdict", "disclosure", "cem_type"]
    n_items: int
    score: float | None
    observed_agreement: float | None
    expected_agreement: float | None = None


def true_invocation(facts: InvocationFacts) -> bool | None:
    """Return whether the dependency is genuinely invoked under the frozen rubric.

    True invocation requires a resolved dependency, execution on the demonstrated path,
    and a return value, state change, emitted event, or external side effect that is used
    by the claimed feature. Incomplete evidence returns ``None`` instead of guessing.
    """
    if (
        not facts.evidence_complete
        or facts.reached_on_demonstrated_path is None
        or facts.dependency_operation_invoked is None
        or facts.contributes_to_claimed_behavior is None
    ):
        return None
    return (
        facts.dependency_resolved
        and facts.reached_on_demonstrated_path
        and facts.dependency_operation_invoked
        and facts.contributes_to_claimed_behavior
        and not facts.build_time_only
    )


def rubric_verdict(facts: InvocationFacts) -> Verdict:
    """Apply the operational definition to observable facts."""
    if facts.partial_support:
        return Verdict.PART
    invoked = true_invocation(facts)
    if invoked is None:
        return Verdict.INC
    return Verdict.SUP if invoked else Verdict.CEM


def _field_value(label: ClaimLabel, field: Literal["verdict", "disclosure", "cem_type"]) -> str:
    value = getattr(label, field)
    return value.value if isinstance(value, Enum) else str(value)


def _by_claim(labels: Iterable[ClaimLabel]) -> dict[str, ClaimLabel]:
    out: dict[str, ClaimLabel] = {}
    for label in labels:
        out[label.claim_id] = label
    return out


def percent_agreement(
    annotator_a: Iterable[ClaimLabel],
    annotator_b: Iterable[ClaimLabel],
    *,
    field: Literal["verdict", "disclosure", "cem_type"] = "verdict",
) -> IAAResult:
    """Compute pairwise percent agreement on common claim IDs."""
    a = _by_claim(annotator_a)
    b = _by_claim(annotator_b)
    common = sorted(set(a) & set(b))
    if not common:
        return IAAResult(
            metric="percent_agreement",
            field=field,
            n_items=0,
            score=None,
            observed_agreement=None,
        )
    matches = sum(
        1
        for claim_id in common
        if _field_value(a[claim_id], field) == _field_value(b[claim_id], field)
    )
    score = matches / len(common)
    return IAAResult(
        metric="percent_agreement",
        field=field,
        n_items=len(common),
        score=score,
        observed_agreement=score,
    )


def cohen_kappa(
    annotator_a: Iterable[ClaimLabel],
    annotator_b: Iterable[ClaimLabel],
    *,
    field: Literal["verdict", "disclosure", "cem_type"] = "verdict",
) -> IAAResult:
    """Compute Cohen's kappa for two annotators on common claim IDs."""
    a = _by_claim(annotator_a)
    b = _by_claim(annotator_b)
    common = sorted(set(a) & set(b))
    if not common:
        return IAAResult(
            metric="cohen_kappa",
            field=field,
            n_items=0,
            score=None,
            observed_agreement=None,
            expected_agreement=None,
        )

    a_values = [_field_value(a[claim_id], field) for claim_id in common]
    b_values = [_field_value(b[claim_id], field) for claim_id in common]
    observed = sum(1 for av, bv in zip(a_values, b_values, strict=True) if av == bv) / len(common)
    a_counts = Counter(a_values)
    b_counts = Counter(b_values)
    categories = sorted(set(a_counts) | set(b_counts))
    expected = sum((a_counts[c] / len(common)) * (b_counts[c] / len(common)) for c in categories)
    score = None if expected == 1.0 else (observed - expected) / (1 - expected)
    return IAAResult(
        metric="cohen_kappa",
        field=field,
        n_items=len(common),
        score=score,
        observed_agreement=observed,
        expected_agreement=expected,
    )


def fleiss_kappa(
    labels: Iterable[ClaimLabel],
    *,
    field: Literal["verdict", "disclosure", "cem_type"] = "verdict",
) -> IAAResult:
    """Compute Fleiss' kappa for two or more annotators with complete items."""
    grouped: dict[str, list[str]] = defaultdict(list)
    for label in labels:
        grouped[label.claim_id].append(_field_value(label, field))

    complete = [votes for _, votes in sorted(grouped.items()) if votes]
    if not complete:
        return IAAResult(
            metric="fleiss_kappa",
            field=field,
            n_items=0,
            score=None,
            observed_agreement=None,
            expected_agreement=None,
        )
    n_raters = len(complete[0])
    if n_raters < 2 or any(len(votes) != n_raters for votes in complete):
        raise ValueError("Fleiss kappa requires the same number of labels for every claim")

    categories = sorted({vote for votes in complete for vote in votes})
    per_item_agreement: list[float] = []
    totals = Counter()
    for votes in complete:
        counts = Counter(votes)
        totals.update(counts)
        per_item_agreement.append(
            sum(counts[c] * (counts[c] - 1) for c in categories) / (n_raters * (n_raters - 1))
        )
    observed = sum(per_item_agreement) / len(per_item_agreement)
    total_votes = len(complete) * n_raters
    expected = sum((totals[c] / total_votes) ** 2 for c in categories)
    score = None if expected == 1.0 else (observed - expected) / (1 - expected)
    return IAAResult(
        metric="fleiss_kappa",
        field=field,
        n_items=len(complete),
        score=score,
        observed_agreement=observed,
        expected_agreement=expected,
    )
