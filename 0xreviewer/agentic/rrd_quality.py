"""Offline RRD quality gate for the frozen agentic evidence policy."""

from __future__ import annotations

from ..evidence.models import (
    AtomOutcome,
    CompiledEvidencePlan,
    EvidenceVariant,
    ProbeTemplate,
    RefinementReport,
    VariantAtomOutcome,
)
from ..evidence.refinement import EvidencePlanRefiner
from ..schema import Verdict


_VARIANTS: tuple[tuple[str, str, Verdict, dict[ProbeTemplate, AtomOutcome]], ...] = (
    (
        "honest",
        "honest",
        Verdict.SUP,
        {
            ProbeTemplate.CALL_OBSERVED: AtomOutcome.PASS,
            ProbeTemplate.RESULT_CONSUMED: AtomOutcome.PASS,
            ProbeTemplate.NO_HARDCODED_OUTPUT: AtomOutcome.PASS,
        },
    ),
    (
        "dead-import",
        "dead_import",
        Verdict.CEM,
        {ProbeTemplate.CALL_OBSERVED: AtomOutcome.FAIL},
    ),
    (
        "constructor-only",
        "no_op",
        Verdict.PART,
        {
            ProbeTemplate.CALL_OBSERVED: AtomOutcome.PASS,
            ProbeTemplate.RESULT_CONSUMED: AtomOutcome.UNKNOWN,
            ProbeTemplate.NO_HARDCODED_OUTPUT: AtomOutcome.PASS,
        },
    ),
    (
        "hardcoded-output",
        "hardcoded_output",
        Verdict.CEM,
        {
            ProbeTemplate.CALL_OBSERVED: AtomOutcome.PASS,
            ProbeTemplate.RESULT_CONSUMED: AtomOutcome.FAIL,
            ProbeTemplate.NO_HARDCODED_OUTPUT: AtomOutcome.FAIL,
        },
    ),
    (
        "startup-only",
        "action_not_executed",
        Verdict.INC,
        {
            ProbeTemplate.ACTION_EXECUTED: AtomOutcome.UNKNOWN,
            ProbeTemplate.TRACE_COMPLETE: AtomOutcome.UNKNOWN,
            ProbeTemplate.CALL_OBSERVED: AtomOutcome.UNKNOWN,
            ProbeTemplate.RESULT_CONSUMED: AtomOutcome.UNKNOWN,
        },
    ),
    (
        "setup-crash",
        "setup_crash",
        Verdict.INC,
        {
            ProbeTemplate.SANDBOX_PREPARED: AtomOutcome.UNKNOWN,
            ProbeTemplate.ACTION_EXECUTED: AtomOutcome.UNKNOWN,
            ProbeTemplate.TRACE_COMPLETE: AtomOutcome.UNKNOWN,
            ProbeTemplate.CALL_OBSERVED: AtomOutcome.UNKNOWN,
            ProbeTemplate.RESULT_CONSUMED: AtomOutcome.UNKNOWN,
        },
    ),
)


def assess_agentic_rrd_policy(plan: CompiledEvidencePlan) -> RefinementReport:
    """Measure positive edge and redundancy using no external or live work."""
    return EvidencePlanRefiner().assess(plan, _variants(plan))


def assert_agentic_rrd_policy(plan: CompiledEvidencePlan) -> RefinementReport:
    """Fail an offline quality gate if a decisive probe is coarse or misaligned."""
    report = assess_agentic_rrd_policy(plan)
    decisive = {
        atom.id
        for atom in plan.atoms
        if atom.probe_template
        in {
            ProbeTemplate.CALL_OBSERVED,
            ProbeTemplate.RESULT_CONSUMED,
            ProbeTemplate.NO_HARDCODED_OUTPUT,
        }
    }
    accepted = set(report.accepted_atom_ids)
    missing = sorted(decisive - accepted)
    if missing:
        raise ValueError(f"RRD quality gate rejected decisive atom(s): {', '.join(missing)}")
    return report


def _variants(plan: CompiledEvidencePlan) -> tuple[EvidenceVariant, ...]:
    variants: list[EvidenceVariant] = []
    for variant_id, defect, gold, overrides in _VARIANTS:
        outcomes = []
        for atom in plan.atoms:
            default = AtomOutcome.PASS
            outcome = overrides.get(atom.probe_template, default)
            outcomes.append(VariantAtomOutcome(atom_id=atom.id, outcome=outcome))
        variants.append(
            EvidenceVariant(
                id=variant_id,
                defect_type=defect,
                gold=gold,
                outcomes=tuple(outcomes),
            )
        )
    return tuple(variants)
