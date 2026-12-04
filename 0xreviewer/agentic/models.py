"""Strict contracts for one bounded Python agentic review."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, ConfigDict, Field

from ..evidence.models import AtomOutcome, CompiledEvidencePlan
from ..schema import Claim, Evidence, Verdict


_FROZEN = ConfigDict(frozen=True, extra="forbid")


class EntryProvenance(str, Enum):
    EXPLICIT = "explicit"
    INFERRED = "inferred"


class SourceUnitKind(str, Enum):
    ASSERTION = "assertion"
    COMPONENT_LIST = "component_list"
    SETUP = "setup"
    DEMO = "demo"
    CONTEXT = "context"
    FUTURE = "future"


class SourceUnit(BaseModel):
    model_config = _FROZEN

    id: str
    source: str
    start: int = Field(ge=0)
    end: int = Field(gt=0)
    text: str = Field(min_length=1, max_length=2000)
    kind: SourceUnitKind
    section: str | None = None
    dependency_candidate_ids: tuple[str, ...] = ()


class IndexedDependencyCandidate(BaseModel):
    model_config = _FROZEN

    id: str
    import_name: str
    package_name: str
    aliases: tuple[str, ...] = ()
    pointers: tuple[str, ...] = ()


class DemoActionType(str, Enum):
    MODULE_STARTUP = "module_startup"
    SCRIPT_MAIN = "script_main"
    ASGI_REQUEST = "asgi_request"


class DemoActionCandidate(BaseModel):
    model_config = _FROZEN

    id: str
    type: DemoActionType
    entry_id: str
    provenance: EntryProvenance
    pointers: tuple[str, ...] = ()
    dependency_candidate_ids: tuple[str, ...] = ()
    dependency_imports: tuple[str, ...] = ()
    app_name: str | None = None
    handler_name: str | None = None
    method: str | None = None
    route: str | None = None
    payload: dict | None = None
    payload_pointer: str | None = None


class ClaimReviewTier(str, Enum):
    DEPENDENCY_INVOCATION = "dependency_invocation"
    PRODUCT_BEHAVIOR = "product_behavior"
    WORKFLOW_INTEGRATION = "workflow_integration"
    MARKETING_OUTCOME = "marketing_outcome"


class ClaimAlias(BaseModel):
    """An extracted atom folded into a canonical Claim Family."""

    model_config = _FROZEN

    source_unit_id: str
    source: str
    start: int = Field(ge=0)
    end: int = Field(gt=0)
    text: str = Field(min_length=1, max_length=2000)
    claimed_behavior: str = Field(min_length=1, max_length=500)
    dependency_candidate_id: str | None = None


class ClaimSemantic(BaseModel):
    model_config = _FROZEN

    claim_id: str
    family_id: str
    family_key: str
    review_tier: ClaimReviewTier
    is_core: bool = True
    source_unit_id: str
    claimed_behavior: str = Field(min_length=1, max_length=500)
    dependency_candidate_id: str | None = None
    aliases: tuple[ClaimAlias, ...] = ()


class VerificationRoute(str, Enum):
    PYTHON_DYNAMIC = "python_dynamic"
    UIPATH_ARTIFACT = "uipath_artifact"
    BEHAVIORAL_OUTPUT = "behavioral_output"
    CROSS_COMPONENT = "cross_component"
    ONCHAIN = "onchain"
    UNSUPPORTED = "unsupported"


class ClaimRouteDecision(BaseModel):
    """Deterministic evidence-modality routing; never a verdict."""

    model_config = _FROZEN

    claim_id: str
    route: VerificationRoute
    reason: str
    pointers: tuple[str, ...] = ()


class FilteredClaimCandidate(BaseModel):
    model_config = _FROZEN

    source_unit_id: str
    dependency_candidate_id: str | None = None
    reason: str


class PythonEntryCandidate(BaseModel):
    model_config = _FROZEN

    id: str
    rel_path: str
    module: str | None = None
    provenance: EntryProvenance
    pointers: tuple[str, ...] = ()


class PythonImportFact(BaseModel):
    model_config = _FROZEN

    module: str
    pointers: tuple[str, ...] = ()


class PythonCodeSnippet(BaseModel):
    model_config = _FROZEN

    pointer: str
    text: str = Field(max_length=1200)


class PythonPackageCandidate(BaseModel):
    model_config = _FROZEN

    import_name: str
    package_name: str
    pointers: tuple[str, ...] = ()


class PythonProjectIndex(BaseModel):
    model_config = _FROZEN

    repo_path: str
    files_scanned: int = Field(ge=0)
    truncated: bool = False
    manifests: tuple[str, ...] = ()
    artifact_files: tuple[str, ...] = ()
    imports: tuple[PythonImportFact, ...] = ()
    snippets: tuple[PythonCodeSnippet, ...] = ()
    inferred_packages: tuple[PythonPackageCandidate, ...] = ()
    entries: tuple[PythonEntryCandidate, ...] = ()
    source_units: tuple[SourceUnit, ...] = ()
    dependency_candidates: tuple[IndexedDependencyCandidate, ...] = ()
    actions: tuple[DemoActionCandidate, ...] = ()
    diagnostics: tuple[str, ...] = ()

    def entry(self, candidate_id: str) -> PythonEntryCandidate | None:
        return next((item for item in self.entries if item.id == candidate_id), None)

    def action(self, candidate_id: str) -> DemoActionCandidate | None:
        return next((item for item in self.actions if item.id == candidate_id), None)


class PlannerDependencyCandidate(BaseModel):
    model_config = _FROZEN

    id: str
    claim_id: str
    package: str
    pointers: tuple[str, ...] = ()


class AgenticAtomDraft(BaseModel):
    """Untrusted LLM output; target and test implementation remain compiler-owned."""

    model_config = _FROZEN

    dimension: str = Field(min_length=1, max_length=80)
    predicate: str = Field(min_length=1, max_length=500)
    probe_template: str = Field(min_length=1, max_length=100)


class AgenticClaimPlanDraft(BaseModel):
    model_config = _FROZEN

    claim_id: str
    dependency_candidate_id: str
    atoms: tuple[AgenticAtomDraft, ...] = ()


class AgenticPlanDraft(BaseModel):
    model_config = _FROZEN

    primary_action_candidate_id: str
    claims: tuple[AgenticClaimPlanDraft, ...]
    selection_reason: str = Field(default="", max_length=500)
    planner_id: str


class CompiledAgenticPlan(BaseModel):
    model_config = _FROZEN

    submission_id: str
    entry: PythonEntryCandidate
    action: DemoActionCandidate
    dependency_candidates: tuple[PlannerDependencyCandidate, ...]
    claim_semantics: tuple[ClaimSemantic, ...] = ()
    setup_packages: tuple[str, ...] = ()
    claim_plans: tuple[CompiledEvidencePlan, ...]
    selection_reason: str
    planner_id: str
    plan_hash: str


class ExecutionStatus(str, Enum):
    COMPLETED = "completed"
    SETUP_FAILED = "setup_failed"
    ENTRY_CRASHED = "entry_crashed"
    TIMEOUT = "timeout"
    UNAVAILABLE = "unavailable"
    BUDGET_EXHAUSTED = "budget_exhausted"


class AgenticExecutionStep(BaseModel):
    model_config = _FROZEN

    stage: str
    status: str
    duration_s: float = Field(ge=0)
    exit_code: int | None = None
    stdout: str = ""
    stderr: str = ""
    detail: str | None = None


class AgenticExecution(BaseModel):
    model_config = _FROZEN

    status: ExecutionStatus
    entry: PythonEntryCandidate
    action: DemoActionCandidate
    dependencies: tuple[str, ...]
    setup_packages: tuple[str, ...] = ()
    steps: tuple[AgenticExecutionStep, ...] = ()
    readiness_status: str | None = None
    startup_status: str | None = None
    action_status: str | None = None
    trace_status: str | None = None
    trace_events: tuple[dict, ...] = ()
    detail: str


class AgenticAtomResult(BaseModel):
    model_config = _FROZEN

    atom_id: str
    dimension: str
    predicate: str
    probe_template: str
    outcome: AtomOutcome
    verdict: Verdict
    evidence: tuple[Evidence, ...] = ()
    reason: str


class AgenticClaimReview(BaseModel):
    model_config = _FROZEN

    claim: Claim
    source_span: str
    family_id: str | None = None
    family_key: str | None = None
    review_tier: ClaimReviewTier = ClaimReviewTier.PRODUCT_BEHAVIOR
    is_core: bool = True
    aliases: tuple[ClaimAlias, ...] = ()
    claimed_behavior: str | None = None
    source_unit_id: str | None = None
    dependency_candidate_id: str
    verification_route: VerificationRoute = VerificationRoute.UNSUPPORTED
    negative_eligible: bool
    plan_hash: str
    atoms: tuple[AgenticAtomResult, ...]
    verdict: Verdict
    rationale: str


class AgenticReviewStatus(str, Enum):
    COMPLETE = "complete"
    PARTIAL = "partial"
    BUDGET_EXHAUSTED = "budget_exhausted"
    FAILED_PREFLIGHT = "failed_preflight"


class AgenticProjectReview(BaseModel):
    model_config = ConfigDict(extra="forbid")

    submission_id: str
    status: AgenticReviewStatus
    model_id: str
    planner_id: str | None = None
    plan_hash: str | None = None
    selected_entry: PythonEntryCandidate | None = None
    selected_action: DemoActionCandidate | None = None
    source_units: tuple[SourceUnit, ...] = ()
    route_decisions: tuple[ClaimRouteDecision, ...] = ()
    deferred_claim_families: tuple[ClaimSemantic, ...] = ()
    filtered_claims: tuple[FilteredClaimCandidate, ...] = ()
    compiled_plan: CompiledAgenticPlan | None = None
    execution: AgenticExecution | None = None
    claims: tuple[AgenticClaimReview, ...] = ()
    skipped_claims: tuple[str, ...] = ()
    extraction_diagnostics: tuple[str, ...] = ()
    diagnostics: tuple[str, ...] = ()
    duration_s: float = Field(ge=0)
    budget_s: int = Field(default=300, ge=1)
