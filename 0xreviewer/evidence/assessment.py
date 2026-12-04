"""Deterministic logical aggregation of atomic evidence observations."""

from __future__ import annotations

import json
from typing import Any

from .models import (
    AtomObservation,
    AtomOutcome,
    AtomicAssessment,
    CompiledEvidencePlan,
    DimensionAssessment,
    EvidenceDimension,
)
from ..schema import Verdict


ATOMIC_DIAGNOSTIC_PREFIX = "atomic_diagnostic="


def assess_atomic_evidence(
    plan: CompiledEvidencePlan,
    observations: tuple[AtomObservation, ...],
    *,
    allow_negative: bool = True,
) -> AtomicAssessment:
    """Aggregate atom outcomes with conservative, correlation-free logical gates."""
    dimensions = tuple(
        _dimension_assessment(dimension, plan, observations)
        for dimension in EvidenceDimension
        if any(atom.dimension is dimension for atom in plan.atoms)
    )
    by_dimension = {item.dimension: item.outcome for item in dimensions}
    invocation = by_dimension.get(EvidenceDimension.INVOCATION, AtomOutcome.UNKNOWN)
    contribution = by_dimension.get(
        EvidenceDimension.BEHAVIORAL_CONTRIBUTION,
        AtomOutcome.UNKNOWN,
    )
    path = by_dimension.get(EvidenceDimension.DEMONSTRATED_PATH, AtomOutcome.UNKNOWN)
    guards = [
        EvidenceDimension.DEPENDENCY_IDENTITY,
        EvidenceDimension.SETUP_COMPLETENESS,
        EvidenceDimension.DEMONSTRATED_PATH,
    ]
    for optional_guard in (
        EvidenceDimension.CLAIM_SEMANTICS,
        EvidenceDimension.DEMO_ENTRY,
        EvidenceDimension.DEMO_ACTION,
        EvidenceDimension.ACTION_COMPLETENESS,
    ):
        if optional_guard in by_dimension:
            guards.append(optional_guard)
    guard_complete = all(by_dimension.get(item) is AtomOutcome.PASS for item in guards)

    if (
        invocation is AtomOutcome.PASS
        and contribution is AtomOutcome.PASS
        and path is AtomOutcome.PASS
    ):
        verdict = Verdict.SUP
        rationale = "invocation and behavioral contribution are both proven"
    elif (
        allow_negative
        and guard_complete
        and invocation is AtomOutcome.PASS
        and contribution is AtomOutcome.FAIL
    ):
        verdict = Verdict.CEM
        rationale = "dependency is invoked, but a complete causal atom disproves contribution"
    elif allow_negative and guard_complete and invocation is AtomOutcome.FAIL:
        verdict = Verdict.CEM
        rationale = "complete demonstrated-path trace contains no dependency invocation"
    elif invocation is AtomOutcome.PASS:
        verdict = Verdict.PART
        rationale = "invocation is proven, but behavioral contribution is incomplete"
    else:
        verdict = Verdict.INC
        rationale = "atomic prerequisites or decisive invocation evidence are incomplete"

    return AtomicAssessment(
        claim_id=plan.claim_id,
        invocation_status=invocation,
        contribution_status=contribution,
        verdict=verdict,
        dimensions=dimensions,
        observations=observations,
        plan_hash=plan.plan_hash,
        rationale=rationale,
    )


def atomic_diagnostic_detail(assessment: AtomicAssessment) -> str:
    payload = assessment.model_dump(mode="json")
    return ATOMIC_DIAGNOSTIC_PREFIX + json.dumps(payload, ensure_ascii=False, sort_keys=True)


def parse_atomic_diagnostic_detail(detail: str | None) -> dict[str, Any] | None:
    if not detail or not detail.startswith(ATOMIC_DIAGNOSTIC_PREFIX):
        return None
    try:
        parsed = json.loads(detail.removeprefix(ATOMIC_DIAGNOSTIC_PREFIX))
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _dimension_assessment(
    dimension: EvidenceDimension,
    plan: CompiledEvidencePlan,
    observations: tuple[AtomObservation, ...],
) -> DimensionAssessment:
    atom_ids = tuple(atom.id for atom in plan.atoms if atom.dimension is dimension)
    outcomes = [item.outcome for item in observations if item.atom_id in atom_ids]
    if dimension is EvidenceDimension.BEHAVIORAL_CONTRIBUTION:
        if AtomOutcome.FAIL in outcomes:
            outcome = AtomOutcome.FAIL
        elif AtomOutcome.PASS in outcomes:
            outcome = AtomOutcome.PASS
        else:
            outcome = AtomOutcome.UNKNOWN
    elif AtomOutcome.PASS in outcomes:
        outcome = AtomOutcome.PASS
    elif outcomes and all(item is AtomOutcome.FAIL for item in outcomes):
        outcome = AtomOutcome.FAIL
    else:
        outcome = AtomOutcome.UNKNOWN
    return DimensionAssessment(
        dimension=dimension,
        outcome=outcome,
        atom_ids=atom_ids,
    )
