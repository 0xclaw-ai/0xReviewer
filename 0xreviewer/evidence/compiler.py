"""Deterministic compiler from LLM-proposed evidence atoms to an executable DAG."""

from __future__ import annotations

import hashlib
import json
import re

from .models import (
    CompiledEvidenceAtom,
    CompiledEvidencePlan,
    EvidenceAtomDraft,
    EvidenceDimension,
    EvidencePlanDraft,
    ProbeTemplate,
)


COMPILER_ID = "atomic-evidence-compiler-v0"
_STACKED = re.compile(r"\b(and|以及|并且|同时)\b", re.IGNORECASE)
_MAX_ATOMS = 24
_PROBE_DIMENSIONS: dict[ProbeTemplate, frozenset[EvidenceDimension]] = {
    ProbeTemplate.CLAIM_ATOMIC: frozenset({EvidenceDimension.CLAIM_SEMANTICS}),
    ProbeTemplate.DEPENDENCY_CANONICAL: frozenset({EvidenceDimension.DEPENDENCY_IDENTITY}),
    ProbeTemplate.DEPENDENCY_DECLARED: frozenset({EvidenceDimension.DEPENDENCY_IDENTITY}),
    ProbeTemplate.DEPENDENCY_IMPORTED: frozenset({EvidenceDimension.DEPENDENCY_IDENTITY}),
    ProbeTemplate.DEMO_ENTRY_EXPLICIT: frozenset({EvidenceDimension.DEMO_ENTRY}),
    ProbeTemplate.DEMO_ACTION_RESOLVED: frozenset({EvidenceDimension.DEMO_ACTION}),
    ProbeTemplate.SANDBOX_PREPARED: frozenset({EvidenceDimension.SETUP_COMPLETENESS}),
    ProbeTemplate.ACTION_EXECUTED: frozenset({EvidenceDimension.ACTION_COMPLETENESS}),
    ProbeTemplate.TRACE_COMPLETE: frozenset({EvidenceDimension.DEMONSTRATED_PATH}),
    ProbeTemplate.CALL_OBSERVED: frozenset({EvidenceDimension.INVOCATION}),
    ProbeTemplate.RESULT_CONSUMED: frozenset({EvidenceDimension.BEHAVIORAL_CONTRIBUTION}),
    ProbeTemplate.COUNTERFACTUAL_EFFECT: frozenset({EvidenceDimension.BEHAVIORAL_CONTRIBUTION}),
    ProbeTemplate.NO_HARDCODED_OUTPUT: frozenset({EvidenceDimension.BEHAVIORAL_CONTRIBUTION}),
    ProbeTemplate.ANCHOR_TRUSTED: frozenset({EvidenceDimension.ANCHOR_PROVENANCE}),
    ProbeTemplate.CONTRACT_DEPLOYED: frozenset({EvidenceDimension.DEPENDENCY_IDENTITY}),
    ProbeTemplate.SOURCE_VERIFIED: frozenset({EvidenceDimension.DEPENDENCY_IDENTITY}),
    ProbeTemplate.DEMO_TX_SUCCESS: frozenset({EvidenceDimension.DEMONSTRATED_PATH}),
    ProbeTemplate.TX_LINKS_CONTRACT: frozenset({EvidenceDimension.INVOCATION}),
}


class EvidencePlanCompileError(ValueError):
    def __init__(self, errors: tuple[str, ...]) -> None:
        self.errors = errors
        super().__init__("; ".join(errors))


class EvidencePlanCompiler:
    """Compile only allowlisted, atomic and acyclic evidence plans."""

    id = COMPILER_ID

    def compile(self, draft: EvidencePlanDraft) -> CompiledEvidencePlan:
        errors: list[str] = []
        if len(draft.atoms) > _MAX_ATOMS:
            errors.append(f"plan has {len(draft.atoms)} atoms; maximum is {_MAX_ATOMS}")

        draft_ids = [atom.id for atom in draft.atoms]
        if len(draft_ids) != len(set(draft_ids)):
            errors.append("draft evidence atom IDs must be unique")
        known_ids = set(draft_ids)
        compiled: list[CompiledEvidenceAtom] = []
        fingerprints: set[str] = set()
        rejected: list[str] = []
        for atom in draft.atoms:
            item, atom_errors = self._compile_atom(atom, known_ids)
            if atom_errors:
                errors.extend(atom_errors)
                continue
            assert item is not None
            if item.fingerprint in fingerprints:
                rejected.append(atom.id)
                continue
            fingerprints.add(item.fingerprint)
            compiled.append(item)

        if errors:
            raise EvidencePlanCompileError(tuple(errors))
        retained_ids = {atom.id for atom in compiled}
        dangling: list[str] = []
        for atom in compiled:
            references = set(atom.depends_on)
            if atom.parent_id:
                references.add(atom.parent_id)
            missing = sorted(references - retained_ids)
            if missing:
                dangling.append(
                    f"{atom.id}: dependency atom(s) removed during deduplication: "
                    f"{', '.join(missing)}"
                )
        if dangling:
            raise EvidencePlanCompileError(tuple(dangling))
        _assert_acyclic(compiled)
        payload = [atom.model_dump(mode="json") for atom in compiled]
        plan_hash = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()[:16]
        return CompiledEvidencePlan(
            claim_id=draft.claim_id,
            atoms=tuple(compiled),
            plan_hash=plan_hash,
            compiler_id=self.id,
            rejected_atom_ids=tuple(rejected),
        )

    def _compile_atom(
        self,
        atom: EvidenceAtomDraft,
        known_ids: set[str],
    ) -> tuple[CompiledEvidenceAtom | None, tuple[str, ...]]:
        errors: list[str] = []
        try:
            probe = ProbeTemplate(atom.probe_template)
        except ValueError:
            return None, (f"{atom.id}: unknown probe template {atom.probe_template!r}",)
        if atom.dimension not in _PROBE_DIMENSIONS[probe]:
            errors.append(f"{atom.id}: probe {probe.value} cannot establish {atom.dimension.value}")
        if _STACKED.search(atom.predicate):
            errors.append(f"{atom.id}: predicate appears stacked rather than atomic")
        if atom.pass_condition.strip() == atom.fail_condition.strip():
            errors.append(f"{atom.id}: pass and fail conditions must differ")
        references = set(atom.depends_on)
        if atom.parent_id:
            references.add(atom.parent_id)
        missing = sorted(references - known_ids)
        if missing:
            errors.append(f"{atom.id}: unknown dependency atom(s): {', '.join(missing)}")
        if atom.id in references:
            errors.append(f"{atom.id}: atom cannot depend on itself")
        if errors:
            return None, tuple(errors)
        fingerprint = _fingerprint(atom, probe)
        return (
            CompiledEvidenceAtom(
                id=atom.id,
                parent_id=atom.parent_id,
                dimension=atom.dimension,
                predicate=atom.predicate.strip(),
                probe_template=probe,
                target=atom.target.strip(),
                depends_on=atom.depends_on,
                pass_condition=atom.pass_condition.strip(),
                fail_condition=atom.fail_condition.strip(),
                target_defects=tuple(sorted(set(atom.target_defects))),
                estimated_cost=atom.estimated_cost,
                fingerprint=fingerprint,
            ),
            (),
        )


def _fingerprint(atom: EvidenceAtomDraft, probe: ProbeTemplate) -> str:
    material = "|".join(
        (
            atom.dimension.value,
            probe.value,
            atom.target.strip().lower(),
            atom.pass_condition.strip().lower(),
            atom.fail_condition.strip().lower(),
            ",".join(sorted(set(atom.target_defects))),
        )
    )
    return hashlib.sha256(material.encode("utf-8")).hexdigest()[:16]


def _assert_acyclic(atoms: list[CompiledEvidenceAtom]) -> None:
    edges = {
        atom.id: tuple(
            dict.fromkeys((*atom.depends_on, *((atom.parent_id,) if atom.parent_id else ())))
        )
        for atom in atoms
    }
    state: dict[str, int] = {}

    def visit(atom_id: str) -> None:
        if state.get(atom_id) == 1:
            raise EvidencePlanCompileError(("evidence plan contains a dependency cycle",))
        if state.get(atom_id) == 2:
            return
        state[atom_id] = 1
        for dependency in edges.get(atom_id, ()):
            if dependency in edges:
                visit(dependency)
        state[atom_id] = 2

    for atom_id in edges:
        visit(atom_id)
