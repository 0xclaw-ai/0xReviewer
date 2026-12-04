"""Compile untrusted agent choices into Python-only allowlisted evidence DAGs."""

from __future__ import annotations

import hashlib
import json

from .models import (
    AgenticAtomDraft,
    AgenticClaimPlanDraft,
    AgenticPlanDraft,
    ClaimSemantic,
    CompiledAgenticPlan,
    PlannerDependencyCandidate,
    PythonProjectIndex,
)
from .rrd_quality import assert_agentic_rrd_policy
from ..claims.models import ResolvedClaim, ResolutionStatus
from ..evidence.compiler import EvidencePlanCompileError, EvidencePlanCompiler
from ..evidence.models import (
    EvidenceAtomDraft,
    EvidenceDimension,
    EvidencePlanDraft,
    ProbeTemplate,
)


_MAX_CLAIMS = 3
_MAX_ATOMS_PER_CLAIM = 9
_ALLOWED = {
    ProbeTemplate.CLAIM_ATOMIC,
    ProbeTemplate.DEPENDENCY_CANONICAL,
    ProbeTemplate.DEPENDENCY_DECLARED,
    ProbeTemplate.DEPENDENCY_IMPORTED,
    ProbeTemplate.DEMO_ENTRY_EXPLICIT,
    ProbeTemplate.DEMO_ACTION_RESOLVED,
    ProbeTemplate.SANDBOX_PREPARED,
    ProbeTemplate.ACTION_EXECUTED,
    ProbeTemplate.TRACE_COMPLETE,
    ProbeTemplate.CALL_OBSERVED,
    ProbeTemplate.RESULT_CONSUMED,
    ProbeTemplate.NO_HARDCODED_OUTPUT,
}
_DIMENSION = {
    ProbeTemplate.CLAIM_ATOMIC: EvidenceDimension.CLAIM_SEMANTICS,
    ProbeTemplate.DEPENDENCY_CANONICAL: EvidenceDimension.DEPENDENCY_IDENTITY,
    ProbeTemplate.DEPENDENCY_DECLARED: EvidenceDimension.DEPENDENCY_IDENTITY,
    ProbeTemplate.DEPENDENCY_IMPORTED: EvidenceDimension.DEPENDENCY_IDENTITY,
    ProbeTemplate.DEMO_ENTRY_EXPLICIT: EvidenceDimension.DEMO_ENTRY,
    ProbeTemplate.DEMO_ACTION_RESOLVED: EvidenceDimension.DEMO_ACTION,
    ProbeTemplate.SANDBOX_PREPARED: EvidenceDimension.SETUP_COMPLETENESS,
    ProbeTemplate.ACTION_EXECUTED: EvidenceDimension.ACTION_COMPLETENESS,
    ProbeTemplate.TRACE_COMPLETE: EvidenceDimension.DEMONSTRATED_PATH,
    ProbeTemplate.CALL_OBSERVED: EvidenceDimension.INVOCATION,
    ProbeTemplate.RESULT_CONSUMED: EvidenceDimension.BEHAVIORAL_CONTRIBUTION,
    ProbeTemplate.NO_HARDCODED_OUTPUT: EvidenceDimension.BEHAVIORAL_CONTRIBUTION,
}
_REQUIRED = (
    ProbeTemplate.CLAIM_ATOMIC,
    ProbeTemplate.DEPENDENCY_CANONICAL,
    ProbeTemplate.DEMO_ACTION_RESOLVED,
    ProbeTemplate.SANDBOX_PREPARED,
    ProbeTemplate.ACTION_EXECUTED,
    ProbeTemplate.TRACE_COMPLETE,
    ProbeTemplate.CALL_OBSERVED,
)
_FROZEN_OPTIONAL = (
    ProbeTemplate.RESULT_CONSUMED,
)
_DEPENDENCIES = {
    ProbeTemplate.CLAIM_ATOMIC: (),
    ProbeTemplate.DEPENDENCY_CANONICAL: (),
    ProbeTemplate.DEPENDENCY_DECLARED: (ProbeTemplate.DEPENDENCY_CANONICAL,),
    ProbeTemplate.DEPENDENCY_IMPORTED: (ProbeTemplate.DEPENDENCY_CANONICAL,),
    ProbeTemplate.DEMO_ENTRY_EXPLICIT: (),
    ProbeTemplate.DEMO_ACTION_RESOLVED: (ProbeTemplate.CLAIM_ATOMIC,),
    ProbeTemplate.SANDBOX_PREPARED: (ProbeTemplate.DEMO_ACTION_RESOLVED,),
    ProbeTemplate.ACTION_EXECUTED: (ProbeTemplate.SANDBOX_PREPARED,),
    ProbeTemplate.TRACE_COMPLETE: (ProbeTemplate.ACTION_EXECUTED,),
    ProbeTemplate.CALL_OBSERVED: (
        ProbeTemplate.DEPENDENCY_CANONICAL,
        ProbeTemplate.TRACE_COMPLETE,
    ),
    ProbeTemplate.RESULT_CONSUMED: (ProbeTemplate.CALL_OBSERVED,),
    ProbeTemplate.NO_HARDCODED_OUTPUT: (ProbeTemplate.CALL_OBSERVED,),
}
_CONDITIONS = {
    ProbeTemplate.CLAIM_ATOMIC: (
        "one exact source unit maps to one dependency-specific behavior",
        "the source unit is compound, setup-only, or unresolved",
    ),
    ProbeTemplate.DEPENDENCY_CANONICAL: (
        "one deterministic dependency candidate is validated",
        "dependency mapping is absent or ambiguous",
    ),
    ProbeTemplate.DEPENDENCY_DECLARED: (
        "a supported manifest declares the dependency",
        "a complete manifest scan finds no declaration",
    ),
    ProbeTemplate.DEPENDENCY_IMPORTED: (
        "a supported Python source imports the dependency",
        "a complete source scan finds no import",
    ),
    ProbeTemplate.DEMO_ENTRY_EXPLICIT: (
        "the selected existing entry is explicitly declared by submission text",
        "the selected entry is inferred or unavailable",
    ),
    ProbeTemplate.DEMO_ACTION_RESOLVED: (
        "one indexed bounded demo action is selected",
        "the selected action is absent or untrusted",
    ),
    ProbeTemplate.SANDBOX_PREPARED: (
        "one E2B clone and install completes",
        "sandbox clone or install does not complete",
    ),
    ProbeTemplate.ACTION_EXECUTED: (
        "the bounded demo action reaches its indexed target",
        "only startup ran or the action did not complete",
    ),
    ProbeTemplate.TRACE_COMPLETE: (
        "the selected entry emits a complete instrumentation trace",
        "the trace is absent, crashes, or times out",
    ),
    ProbeTemplate.CALL_OBSERVED: (
        "the complete trace contains a matching dependency call",
        "the complete trace contains no matching dependency call",
    ),
    ProbeTemplate.RESULT_CONSUMED: (
        "the trace observes use of a matching call result",
        "a complete trace observes no use of the call result",
    ),
    ProbeTemplate.NO_HARDCODED_OUTPUT: (
        "no deterministic hardcoded replacement is proven",
        "a call result is discarded and replaced by a constant",
    ),
}
_DEFAULT_PREDICATES = {
    ProbeTemplate.CLAIM_ATOMIC: "The source assertion describes one dependency-specific behavior",
    ProbeTemplate.DEPENDENCY_CANONICAL: "The claim maps to one validated Python dependency",
    ProbeTemplate.DEPENDENCY_DECLARED: "A Python manifest declares the claimed dependency",
    ProbeTemplate.DEPENDENCY_IMPORTED: "Python source imports the claimed dependency",
    ProbeTemplate.DEMO_ENTRY_EXPLICIT: "The selected demo entry has explicit provenance",
    ProbeTemplate.DEMO_ACTION_RESOLVED: "The selected demo action has an indexed bounded target",
    ProbeTemplate.SANDBOX_PREPARED: "The selected project setup completes in E2B",
    ProbeTemplate.ACTION_EXECUTED: "The selected demo action executes after application startup",
    ProbeTemplate.TRACE_COMPLETE: "The selected demo entry emits a complete trace",
    ProbeTemplate.CALL_OBSERVED: "The selected demo path calls the claimed dependency",
    ProbeTemplate.RESULT_CONSUMED: "The selected demo path consumes the dependency call result",
    ProbeTemplate.NO_HARDCODED_OUTPUT: "No constant replaces the dependency call result",
}


class AgenticPlanCompileError(ValueError):
    pass


def planner_dependency_candidates(
    resolved_claims: tuple[ResolvedClaim, ...],
) -> tuple[PlannerDependencyCandidate, ...]:
    out: list[PlannerDependencyCandidate] = []
    for resolved in resolved_claims:
        for validation in resolved.dependency_validations:
            if not validation.validated:
                continue
            digest = hashlib.sha256(
                f"{resolved.draft.id}|{validation.candidate}".encode("utf-8")
            ).hexdigest()[:12]
            out.append(
                PlannerDependencyCandidate(
                    id=f"dep:{digest}",
                    claim_id=resolved.draft.id,
                    package=validation.candidate,
                    pointers=validation.pointers,
                )
            )
    return tuple(out)


class AgenticPlanCompiler:
    """Reject every plan that is not bounded, indexed, Python-only and allowlisted."""

    def __init__(self, evidence_compiler: EvidencePlanCompiler | None = None) -> None:
        self.evidence_compiler = evidence_compiler or EvidencePlanCompiler()

    def compile(
        self,
        submission_id: str,
        draft: AgenticPlanDraft,
        *,
        index: PythonProjectIndex,
        resolved_claims: tuple[ResolvedClaim, ...],
        dependencies: tuple[PlannerDependencyCandidate, ...],
        claim_semantics: tuple[ClaimSemantic, ...] = (),
    ) -> CompiledAgenticPlan:
        action = index.action(draft.primary_action_candidate_id)
        if action is None:
            raise AgenticPlanCompileError("planner selected an unknown action candidate")
        entry = index.entry(action.entry_id)
        if entry is None:
            raise AgenticPlanCompileError("selected action references an unknown entry candidate")
        if len(draft.claims) > _MAX_CLAIMS:
            raise AgenticPlanCompileError(f"planner selected more than {_MAX_CLAIMS} claims")

        resolved_by_id = {item.draft.id: item for item in resolved_claims}
        dependency_by_id = {item.id: item for item in dependencies}
        semantic_by_claim = {item.claim_id: item for item in claim_semantics}
        claim_ids: set[str] = set()
        selected_dependencies: list[PlannerDependencyCandidate] = []
        compiled_plans = []
        for claim_draft in draft.claims:
            if claim_draft.claim_id in claim_ids:
                raise AgenticPlanCompileError("planner emitted a duplicate claim plan")
            claim_ids.add(claim_draft.claim_id)
            resolved = resolved_by_id.get(claim_draft.claim_id)
            if resolved is None:
                raise AgenticPlanCompileError(
                    f"planner selected unknown claim {claim_draft.claim_id!r}"
                )
            if resolved.dependency_resolution is not ResolutionStatus.UNIQUE:
                raise AgenticPlanCompileError(
                    f"claim {claim_draft.claim_id!r} lacks one unique dependency"
                )
            dependency = dependency_by_id.get(claim_draft.dependency_candidate_id)
            if dependency is None or dependency.claim_id != claim_draft.claim_id:
                raise AgenticPlanCompileError(
                    f"claim {claim_draft.claim_id!r} selected an invalid dependency candidate"
                )
            semantic = semantic_by_claim.get(claim_draft.claim_id)
            if (
                semantic is not None
                and dependency.package not in action.dependency_imports
            ):
                raise AgenticPlanCompileError(
                    f"selected action cannot reach claim {claim_draft.claim_id!r} dependency"
                )
            selected_dependencies.append(dependency)
            try:
                compiled_plan = self.evidence_compiler.compile(
                    self._evidence_draft(claim_draft, resolved, dependency, entry.rel_path)
                )
                assert_agentic_rrd_policy(compiled_plan)
                compiled_plans.append(compiled_plan)
            except EvidencePlanCompileError as exc:
                raise AgenticPlanCompileError(str(exc)) from exc
            except ValueError as exc:
                raise AgenticPlanCompileError(str(exc)) from exc
        if not compiled_plans:
            raise AgenticPlanCompileError("planner selected no executable Python claims")

        material = {
            "action": action.id,
            "dependencies": [item.id for item in selected_dependencies],
            "setup_packages": _setup_packages(index, selected_dependencies),
            "plans": [item.plan_hash for item in compiled_plans],
            "planner": draft.planner_id,
        }
        plan_hash = hashlib.sha256(
            json.dumps(material, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()[:16]
        return CompiledAgenticPlan(
            submission_id=submission_id,
            entry=entry,
            action=action,
            dependency_candidates=tuple(selected_dependencies),
            claim_semantics=tuple(
                item for item in claim_semantics if item.claim_id in claim_ids
            ),
            setup_packages=_setup_packages(index, selected_dependencies),
            claim_plans=tuple(compiled_plans),
            selection_reason=draft.selection_reason,
            planner_id=draft.planner_id,
            plan_hash=plan_hash,
        )

    def _evidence_draft(
        self,
        claim_draft: AgenticClaimPlanDraft,
        resolved: ResolvedClaim,
        dependency: PlannerDependencyCandidate,
        entry_path: str,
    ) -> EvidencePlanDraft:
        if len(claim_draft.atoms) > _MAX_ATOMS_PER_CLAIM:
            raise AgenticPlanCompileError(
                f"claim {claim_draft.claim_id!r} exceeds {_MAX_ATOMS_PER_CLAIM} atoms"
            )
        proposed: dict[ProbeTemplate, AgenticAtomDraft] = {}
        for atom in claim_draft.atoms:
            try:
                probe = ProbeTemplate(atom.probe_template)
                dimension = EvidenceDimension(atom.dimension)
            except ValueError as exc:
                raise AgenticPlanCompileError(
                    f"claim {claim_draft.claim_id!r} proposed an unknown probe or dimension"
                ) from exc
            if probe not in _ALLOWED:
                raise AgenticPlanCompileError(
                    f"probe {probe.value!r} is disabled in Python agentic v1"
                )
            if dimension is not _DIMENSION[probe]:
                raise AgenticPlanCompileError(
                    f"probe {probe.value!r} cannot establish dimension {dimension.value!r}"
                )
            if probe in proposed:
                raise AgenticPlanCompileError(f"duplicate probe {probe.value!r}")
            proposed[probe] = atom

        probes = list(_REQUIRED)
        probes.extend(_FROZEN_OPTIONAL)
        probes.extend(probe for probe in proposed if probe not in probes)
        if len(probes) > _MAX_ATOMS_PER_CLAIM:
            raise AgenticPlanCompileError(f"compiled claim exceeds {_MAX_ATOMS_PER_CLAIM} atoms")
        ids = {probe: f"{claim_draft.claim_id}:{probe.value}" for probe in probes}
        atoms = []
        for probe in probes:
            pass_condition, fail_condition = _CONDITIONS[probe]
            target = (
                entry_path
                if probe
                in {
                    ProbeTemplate.DEMO_ENTRY_EXPLICIT,
                    ProbeTemplate.DEMO_ACTION_RESOLVED,
                    ProbeTemplate.SANDBOX_PREPARED,
                    ProbeTemplate.ACTION_EXECUTED,
                    ProbeTemplate.TRACE_COMPLETE,
                }
                else dependency.package
            )
            atoms.append(
                EvidenceAtomDraft(
                    id=ids[probe],
                    dimension=_DIMENSION[probe],
                    predicate=(
                        proposed[probe].predicate
                        if probe in proposed and probe not in _REQUIRED
                        else _DEFAULT_PREDICATES[probe]
                    ),
                    probe_template=probe.value,
                    target=target,
                    depends_on=tuple(ids[item] for item in _DEPENDENCIES[probe] if item in ids),
                    pass_condition=pass_condition,
                    fail_condition=fail_condition,
                    target_defects=_target_defects(probe),
                    estimated_cost=_cost(probe),
                )
            )
        return EvidencePlanDraft(
            claim_id=claim_draft.claim_id,
            atoms=tuple(atoms),
            proposer_id=resolved.draft.extractor_id,
            source_span=resolved.draft.source_span.text,
        )


def _target_defects(probe: ProbeTemplate) -> tuple[str, ...]:
    if probe is ProbeTemplate.CALL_OBSERVED:
        return ("absent", "dead_import", "off_path", "stub")
    if probe in {ProbeTemplate.RESULT_CONSUMED, ProbeTemplate.NO_HARDCODED_OUTPUT}:
        return ("no_op", "hardcoded_output")
    return ()


def _cost(probe: ProbeTemplate) -> int:
    if probe in {
        ProbeTemplate.SANDBOX_PREPARED,
        ProbeTemplate.ACTION_EXECUTED,
        ProbeTemplate.TRACE_COMPLETE,
        ProbeTemplate.CALL_OBSERVED,
        ProbeTemplate.RESULT_CONSUMED,
    }:
        return 20
    return 1


def _setup_packages(
    index: PythonProjectIndex,
    dependencies: list[PlannerDependencyCandidate],
) -> tuple[str, ...]:
    target_roots = [item.package.split(".", 1)[0].replace("-", "_") for item in dependencies]
    candidates = list(index.inferred_packages)
    ordered = sorted(
        candidates,
        key=lambda item: (
            0 if item.import_name in target_roots else 1,
            item.package_name,
        ),
    )
    packages: list[str] = []
    for candidate in ordered:
        package = candidate.package_name
        if package not in packages:
            packages.append(package)
        if len(packages) >= 5:
            break
    return tuple(packages)
