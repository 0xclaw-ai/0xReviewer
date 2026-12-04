"""RRD-style decomposition quality checks over controlled CEM variants."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import math

from .compiler import EvidencePlanCompiler
from .models import (
    AtomOutcome,
    AtomQuality,
    CompiledEvidenceAtom,
    CompiledEvidencePlan,
    EvidenceAtomDraft,
    EvidenceDimension,
    EvidencePlanDraft,
    EvidenceVariant,
    RefinementReport,
)
from ..schema import Verdict


_DECISION_DIMENSIONS = {
    EvidenceDimension.INVOCATION,
    EvidenceDimension.BEHAVIORAL_CONTRIBUTION,
}

VariantEvaluator = Callable[[CompiledEvidencePlan], tuple[EvidenceVariant, ...]]
AtomDecomposer = Callable[
    [EvidenceAtomDraft, tuple[EvidenceVariant, ...]],
    tuple[EvidenceAtomDraft, ...],
]


@dataclass(frozen=True)
class RecursiveRefinementResult:
    plan: CompiledEvidencePlan
    report: RefinementReport
    rounds: int
    stopped_reason: str


class EvidencePlanRefiner:
    """Filter misaligned/redundant atoms and recursively split coarse decision atoms."""

    def __init__(
        self,
        *,
        compiler: EvidencePlanCompiler | None = None,
        max_depth: int = 3,
        rejection_budget: int = 15,
        correlation_threshold: float = 0.95,
    ) -> None:
        self.compiler = compiler or EvidencePlanCompiler()
        self.max_depth = max_depth
        self.rejection_budget = rejection_budget
        self.correlation_threshold = correlation_threshold

    def assess(
        self,
        plan: CompiledEvidencePlan,
        variants: tuple[EvidenceVariant, ...],
    ) -> RefinementReport:
        qualities = [_base_quality(atom, variants) for atom in plan.atoms]
        qualities = _apply_redundancy(
            plan,
            variants,
            qualities,
            threshold=self.correlation_threshold,
        )
        accepted = tuple(item.atom_id for item in qualities if item.accepted)
        decomposition = tuple(item.atom_id for item in qualities if item.needs_decomposition)
        rejected = tuple(
            item.atom_id for item in qualities if not item.accepted and not item.needs_decomposition
        )
        return RefinementReport(
            plan_hash=plan.plan_hash,
            qualities=tuple(qualities),
            accepted_atom_ids=accepted,
            decomposition_atom_ids=decomposition,
            rejected_atom_ids=rejected,
        )

    def refine(
        self,
        initial: EvidencePlanDraft,
        *,
        evaluate: VariantEvaluator,
        decompose: AtomDecomposer,
    ) -> RecursiveRefinementResult:
        atoms = list(initial.atoms)
        depths = {atom.id: 0 for atom in atoms}
        rejected_total = 0
        rounds = 0
        stopped_reason = "saturated"
        while True:
            rounds += 1
            plan = self.compiler.compile(initial.model_copy(update={"atoms": tuple(atoms)}))
            variants = evaluate(plan)
            report = self.assess(plan, variants)
            if not report.decomposition_atom_ids:
                break
            by_id = {atom.id: atom for atom in atoms}
            next_atoms = [
                atom
                for atom in atoms
                if atom.id not in report.decomposition_atom_ids
                and atom.id not in report.rejected_atom_ids
            ]
            produced = 0
            for atom_id in report.decomposition_atom_ids:
                atom = by_id[atom_id]
                depth = depths.get(atom_id, 0)
                if depth >= self.max_depth:
                    rejected_total += 1
                    continue
                children = decompose(atom, variants)
                for child in children:
                    normalized = child.model_copy(
                        update={
                            "parent_id": atom.parent_id,
                            "depends_on": atom.depends_on,
                        }
                    )
                    next_atoms.append(normalized)
                    depths[normalized.id] = depth + 1
                    produced += 1
                if not children:
                    rejected_total += 1
            rejected_total += len(report.rejected_atom_ids)
            atoms = next_atoms
            if rejected_total >= self.rejection_budget:
                stopped_reason = "rejection_budget"
                break
            if produced == 0:
                stopped_reason = "max_depth_or_no_novel_atoms"
                break

        final_plan = self.compiler.compile(initial.model_copy(update={"atoms": tuple(atoms)}))
        final_report = self.assess(final_plan, evaluate(final_plan))
        accepted_ids = set(final_report.accepted_atom_ids)
        accepted_atoms = []
        for atom in final_plan.atoms:
            if atom.id not in accepted_ids:
                continue
            accepted_atoms.append(
                atom.model_copy(
                    update={
                        "parent_id": atom.parent_id if atom.parent_id in accepted_ids else None,
                        "depends_on": tuple(
                            item for item in atom.depends_on if item in accepted_ids
                        ),
                    }
                )
            )
        executable = self.compiler.compile(
            EvidencePlanDraft(
                claim_id=initial.claim_id,
                atoms=tuple(_to_draft(atom) for atom in accepted_atoms),
                proposer_id=initial.proposer_id,
                source_span=initial.source_span,
            )
        )
        return RecursiveRefinementResult(
            plan=executable,
            report=final_report,
            rounds=rounds,
            stopped_reason=stopped_reason,
        )


def _base_quality(
    atom: CompiledEvidenceAtom,
    variants: tuple[EvidenceVariant, ...],
) -> AtomQuality:
    selected = tuple(
        variant
        for variant in variants
        if variant.gold is Verdict.SUP
        or not atom.target_defects
        or variant.defect_type in atom.target_defects
    )
    known = [
        (variant, outcome)
        for variant in selected
        if (outcome := variant.outcome_for(atom.id)) in {AtomOutcome.PASS, AtomOutcome.FAIL}
    ]
    coverage = len(known) / len(selected) if selected else 0.0
    if atom.dimension not in _DECISION_DIMENSIONS:
        return AtomQuality(
            atom_id=atom.id,
            accepted=coverage > 0,
            needs_decomposition=False,
            coverage=coverage,
            reason=(
                "valid prerequisite atom"
                if coverage > 0
                else "prerequisite atom has no executable observations"
            ),
        )

    sup = [outcome for variant, outcome in known if variant.gold is Verdict.SUP]
    cem = [outcome for variant, outcome in known if variant.gold is Verdict.CEM]
    if not sup or not cem:
        return AtomQuality(
            atom_id=atom.id,
            accepted=False,
            needs_decomposition=True,
            coverage=coverage,
            reason="decision atom lacks both honest and target-CEM observations",
        )
    sup_pass = sum(outcome is AtomOutcome.PASS for outcome in sup) / len(sup)
    cem_pass = sum(outcome is AtomOutcome.PASS for outcome in cem) / len(cem)
    edge = sup_pass - cem_pass
    target_cem_passed = any(outcome is AtomOutcome.PASS for outcome in cem)
    accepted = edge > 0 and not target_cem_passed
    return AtomQuality(
        atom_id=atom.id,
        accepted=accepted,
        needs_decomposition=not accepted,
        edge=edge,
        coverage=coverage,
        reason=(
            "positive, discriminative decision atom"
            if accepted
            else "misaligned or too coarse across honest/CEM variants"
        ),
    )


def _apply_redundancy(
    plan: CompiledEvidencePlan,
    variants: tuple[EvidenceVariant, ...],
    qualities: list[AtomQuality],
    *,
    threshold: float,
) -> list[AtomQuality]:
    by_id = {atom.id: atom for atom in plan.atoms}
    kept: list[str] = []
    out: list[AtomQuality] = []
    for quality in sorted(
        qualities,
        key=lambda item: (by_id[item.atom_id].estimated_cost, item.atom_id),
    ):
        if not quality.accepted:
            out.append(quality)
            continue
        atom = by_id[quality.atom_id]
        redundant = next(
            (
                other_id
                for other_id in kept
                if by_id[other_id].dimension is atom.dimension
                and _outcome_correlation(atom.id, other_id, variants) >= threshold
            ),
            None,
        )
        if redundant is not None:
            out.append(
                quality.model_copy(
                    update={
                        "accepted": False,
                        "redundant_with": redundant,
                        "reason": "empirically redundant outcome vector",
                    }
                )
            )
        else:
            kept.append(atom.id)
            out.append(quality)
    order = {atom.id: index for index, atom in enumerate(plan.atoms)}
    return sorted(out, key=lambda item: order[item.atom_id])


def _outcome_correlation(
    left_id: str,
    right_id: str,
    variants: tuple[EvidenceVariant, ...],
) -> float:
    pairs: list[tuple[float, float]] = []
    for variant in variants:
        left = variant.outcome_for(left_id)
        right = variant.outcome_for(right_id)
        if left not in {AtomOutcome.PASS, AtomOutcome.FAIL} or right not in {
            AtomOutcome.PASS,
            AtomOutcome.FAIL,
        }:
            continue
        pairs.append(
            (1.0 if left is AtomOutcome.PASS else 0.0, 1.0 if right is AtomOutcome.PASS else 0.0)
        )
    if len(pairs) < 3:
        return 0.0
    left_values = [item[0] for item in pairs]
    right_values = [item[1] for item in pairs]
    if left_values == right_values:
        return 1.0
    left_mean = sum(left_values) / len(left_values)
    right_mean = sum(right_values) / len(right_values)
    numerator = sum((left - left_mean) * (right - right_mean) for left, right in pairs)
    left_var = sum((value - left_mean) ** 2 for value in left_values)
    right_var = sum((value - right_mean) ** 2 for value in right_values)
    denominator = math.sqrt(left_var * right_var)
    return numerator / denominator if denominator else 0.0


def _to_draft(atom: CompiledEvidenceAtom) -> EvidenceAtomDraft:
    return EvidenceAtomDraft(
        id=atom.id,
        parent_id=atom.parent_id,
        dimension=atom.dimension,
        predicate=atom.predicate,
        probe_template=atom.probe_template.value,
        target=atom.target,
        depends_on=atom.depends_on,
        pass_condition=atom.pass_condition,
        fail_condition=atom.fail_condition,
        target_defects=atom.target_defects,
        estimated_cost=atom.estimated_cost,
    )
