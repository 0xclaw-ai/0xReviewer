"""Contracts for recursive, invocation-grounded atomic evidence planning."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..schema import Evidence, Verdict


_FROZEN = ConfigDict(frozen=True, extra="forbid")


class EvidenceDimension(str, Enum):
    CLAIM_SEMANTICS = "claim_semantics"
    DEPENDENCY_IDENTITY = "dependency_identity"
    DEMO_ENTRY = "demo_entry"
    DEMO_ACTION = "demo_action"
    SETUP_COMPLETENESS = "setup_completeness"
    ACTION_COMPLETENESS = "action_completeness"
    DEMONSTRATED_PATH = "demonstrated_path"
    INVOCATION = "invocation"
    BEHAVIORAL_CONTRIBUTION = "behavioral_contribution"
    ANCHOR_PROVENANCE = "anchor_provenance"


class AtomOutcome(str, Enum):
    PASS = "pass"
    FAIL = "fail"
    UNKNOWN = "unknown"
    NOT_APPLICABLE = "not_applicable"


class ProbeTemplate(str, Enum):
    CLAIM_ATOMIC = "claim_atomic"
    DEPENDENCY_CANONICAL = "dependency_canonical"
    DEPENDENCY_DECLARED = "dependency_declared"
    DEPENDENCY_IMPORTED = "dependency_imported"
    DEMO_ENTRY_EXPLICIT = "demo_entry_explicit"
    DEMO_ACTION_RESOLVED = "demo_action_resolved"
    SANDBOX_PREPARED = "sandbox_prepared"
    ACTION_EXECUTED = "action_executed"
    TRACE_COMPLETE = "trace_complete"
    CALL_OBSERVED = "call_observed"
    RESULT_CONSUMED = "result_consumed"
    COUNTERFACTUAL_EFFECT = "counterfactual_effect"
    NO_HARDCODED_OUTPUT = "no_hardcoded_output"
    ANCHOR_TRUSTED = "anchor_trusted"
    CONTRACT_DEPLOYED = "contract_deployed"
    SOURCE_VERIFIED = "source_verified"
    DEMO_TX_SUCCESS = "demo_tx_success"
    TX_LINKS_CONTRACT = "tx_links_contract"


class EvidenceAtomDraft(BaseModel):
    """Untrusted LLM proposal. It is neither executable nor evidence."""

    model_config = _FROZEN

    id: str
    parent_id: str | None = None
    dimension: EvidenceDimension
    predicate: str = Field(min_length=1, max_length=500)
    probe_template: str = Field(min_length=1, max_length=100)
    target: str = Field(min_length=1, max_length=500)
    depends_on: tuple[str, ...] = ()
    pass_condition: str = Field(min_length=1, max_length=500)
    fail_condition: str = Field(min_length=1, max_length=500)
    target_defects: tuple[str, ...] = ()
    estimated_cost: int = Field(default=1, ge=1, le=100)


class EvidencePlanDraft(BaseModel):
    """A proposed decomposition; all atoms still require deterministic compilation."""

    model_config = _FROZEN

    claim_id: str
    atoms: tuple[EvidenceAtomDraft, ...]
    proposer_id: str
    source_span: str | None = None


class CompiledEvidenceAtom(BaseModel):
    model_config = _FROZEN

    id: str
    parent_id: str | None = None
    dimension: EvidenceDimension
    predicate: str
    probe_template: ProbeTemplate
    target: str
    depends_on: tuple[str, ...] = ()
    pass_condition: str
    fail_condition: str
    target_defects: tuple[str, ...] = ()
    estimated_cost: int
    fingerprint: str


class CompiledEvidencePlan(BaseModel):
    model_config = _FROZEN

    claim_id: str
    atoms: tuple[CompiledEvidenceAtom, ...]
    plan_hash: str
    compiler_id: str
    rejected_atom_ids: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _unique_atoms(self) -> CompiledEvidencePlan:
        ids = [atom.id for atom in self.atoms]
        if len(ids) != len(set(ids)):
            raise ValueError("compiled evidence atom IDs must be unique")
        return self


class AtomObservation(BaseModel):
    model_config = _FROZEN

    atom_id: str
    dimension: EvidenceDimension
    outcome: AtomOutcome
    complete: bool
    evidence: tuple[Evidence, ...] = ()
    reason: str


class DimensionAssessment(BaseModel):
    model_config = _FROZEN

    dimension: EvidenceDimension
    outcome: AtomOutcome
    atom_ids: tuple[str, ...] = ()


class AtomicAssessment(BaseModel):
    """Two-layer deterministic assessment derived only from atom observations."""

    model_config = _FROZEN

    claim_id: str
    invocation_status: AtomOutcome
    contribution_status: AtomOutcome
    verdict: Verdict
    dimensions: tuple[DimensionAssessment, ...]
    observations: tuple[AtomObservation, ...]
    plan_hash: str
    rationale: str


class VariantAtomOutcome(BaseModel):
    model_config = _FROZEN

    atom_id: str
    outcome: AtomOutcome


class EvidenceVariant(BaseModel):
    """Ground-truth-controlled response analogue used by recursive refinement."""

    model_config = _FROZEN

    id: str
    defect_type: str
    gold: Verdict
    outcomes: tuple[VariantAtomOutcome, ...]

    def outcome_for(self, atom_id: str) -> AtomOutcome | None:
        return next(
            (item.outcome for item in self.outcomes if item.atom_id == atom_id),
            None,
        )


class AtomQuality(BaseModel):
    model_config = _FROZEN

    atom_id: str
    accepted: bool
    needs_decomposition: bool
    edge: float | None = None
    coverage: float
    redundant_with: str | None = None
    reason: str


class RefinementReport(BaseModel):
    model_config = _FROZEN

    plan_hash: str
    qualities: tuple[AtomQuality, ...]
    accepted_atom_ids: tuple[str, ...]
    decomposition_atom_ids: tuple[str, ...]
    rejected_atom_ids: tuple[str, ...]
