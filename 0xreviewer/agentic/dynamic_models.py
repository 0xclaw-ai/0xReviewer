"""Strict contracts for autonomous E2B discovery and pristine replay."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..schema import Verdict


_FROZEN = ConfigDict(frozen=True, extra="forbid")


class DynamicClaimTier(str, Enum):
    DEPENDENCY_INVOCATION = "dependency_invocation"
    PRODUCT_BEHAVIOR = "product_behavior"


class DynamicActionType(str, Enum):
    MODULE_STARTUP = "module_startup"
    SCRIPT_MAIN = "script_main"
    PYTHON_CALL = "python_call"
    ASGI_REQUEST = "asgi_request"


class RequiredEnvKind(str, Enum):
    OPAQUE = "opaque"
    URL = "url"
    INTEGER = "integer"


class RequiredEnv(BaseModel):
    model_config = _FROZEN

    name: str = Field(pattern=r"^[A-Z][A-Z0-9_]{1,127}$")
    kind: RequiredEnvKind = RequiredEnvKind.OPAQUE


class DynamicSetupRecipe(BaseModel):
    model_config = _FROZEN

    manifest_path: str | None = Field(default=None, max_length=500)
    extra_packages: tuple[str, ...] = Field(default=(), max_length=10)
    required_env: tuple[RequiredEnv, ...] = Field(default=(), max_length=20)


class DynamicActionRecipe(BaseModel):
    model_config = _FROZEN

    type: DynamicActionType
    entry: str = Field(min_length=1, max_length=500)
    module: str | None = Field(default=None, max_length=500)
    callable: str | None = Field(default=None, max_length=500)
    args: tuple[Any, ...] = Field(default=(), max_length=20)
    kwargs: dict[str, Any] = Field(default_factory=dict)
    app_name: str | None = Field(default=None, max_length=100)
    handler_name: str | None = Field(default=None, max_length=200)
    method: str | None = Field(default=None, max_length=20)
    route: str | None = Field(default=None, max_length=500)
    payload: Any | None = None

    @model_validator(mode="after")
    def _validate_shape(self) -> DynamicActionRecipe:
        if self.type is DynamicActionType.PYTHON_CALL and not self.callable:
            raise ValueError("python_call requires callable")
        if self.type is DynamicActionType.ASGI_REQUEST:
            if not self.method or self.route is None:
                raise ValueError("asgi_request requires method and route")
        if self.type is not DynamicActionType.PYTHON_CALL and (self.args or self.kwargs):
            raise ValueError("args and kwargs are allowed only for python_call")
        return self


class DynamicVerificationRecipe(BaseModel):
    model_config = _FROZEN

    claim_id: str = Field(min_length=1, max_length=200)
    repo_index: int = Field(ge=0, le=100)
    repo_commit: str = Field(pattern=r"^[0-9a-f]{40}$")
    import_name: str = Field(pattern=r"^[A-Za-z_][A-Za-z0-9_.]*$")
    package_name: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
    workdir: str = Field(default=".", min_length=1, max_length=500)
    setup: DynamicSetupRecipe = Field(default_factory=DynamicSetupRecipe)
    action: DynamicActionRecipe
    exploration_summary: str = Field(default="", max_length=2000)


class DynamicVerificationProposal(BaseModel):
    """Untrusted structured output produced by the sandbox exploration agent."""

    model_config = _FROZEN

    recipes: tuple[DynamicVerificationRecipe, ...] = Field(min_length=1, max_length=3)


class DynamicClaimTarget(BaseModel):
    model_config = _FROZEN

    claim_id: str
    source_claim_id: str
    text: str
    semantic_key: str
    import_name: str
    package_name: str
    tier: DynamicClaimTier = DynamicClaimTier.DEPENDENCY_INVOCATION
    repo_indices: tuple[int, ...]
    preferred_repo_index: int
    pointers: tuple[str, ...] = ()


class RepositorySnapshot(BaseModel):
    model_config = _FROZEN

    repo_index: int
    canonical_url: str
    commit_sha: str
    local_path: str
    files: tuple[str, ...]
    directories: tuple[str, ...]
    imports: dict[str, tuple[str, ...]]
    manifests: dict[str, tuple[str, ...]]
    allowed_env_names: tuple[str, ...] = ()


class DynamicWorkspace(BaseModel):
    model_config = _FROZEN

    submission_id: str
    claim_text: str
    repositories: tuple[RepositorySnapshot, ...]
    targets: tuple[DynamicClaimTarget, ...]
    eligible_target_count: int = Field(default=0, ge=0)
    targets_truncated: bool = False
    claim_scope_complete: bool = False
    uncovered_semantic_keys: tuple[str, ...] = ()


class CompiledDynamicRecipe(BaseModel):
    model_config = _FROZEN

    recipe: DynamicVerificationRecipe
    canonical_url: str
    install_packages: tuple[str, ...] = ()
    explicit_action: bool = False
    plan_hash: str


class AgentExplorationRecord(BaseModel):
    model_config = _FROZEN

    status: str
    model_id: str
    sandbox_id: str | None = None
    duration_s: float = Field(ge=0)
    proposal: DynamicVerificationProposal | None = None
    checks: tuple[ExplorationRecipeCheck, ...] = ()
    events: tuple[dict[str, Any], ...] = ()
    diff: str = ""
    detail: str = ""


class ReplayStep(BaseModel):
    model_config = _FROZEN

    stage: str
    status: str
    duration_s: float = Field(ge=0)
    exit_code: int | None = None
    stdout: str = ""
    stderr: str = ""


class PristineReplay(BaseModel):
    model_config = _FROZEN

    claim_id: str
    plan_hash: str
    repo_index: int
    repo_commit: str
    status: str
    action_status: str | None = None
    trace_status: str | None = None
    trace_events: tuple[dict[str, Any], ...] = ()
    steps: tuple[ReplayStep, ...] = ()
    source_clean: bool = False
    repairability: bool = False
    verdict: Verdict = Verdict.INC
    rationale: str = ""


class ExplorationRecipeCheck(BaseModel):
    """Untrusted discovery-sandbox trace used only to gate recipe submission."""

    model_config = _FROZEN

    attempt: int = Field(ge=1)
    claim_id: str
    plan_hash: str
    repo_index: int
    import_name: str
    status: str
    call_observed: bool = False
    trace_status: str | None = None
    action_status: str | None = None
    trace_events: tuple[dict[str, Any], ...] = ()
    exit_code: int | None = None
    stdout: str = ""
    stderr: str = ""


class AutonomousDynamicReview(BaseModel):
    model_config = ConfigDict(extra="forbid")

    submission_id: str
    status: str
    model_id: str
    model_base_url: str | None = None
    package_versions: dict[str, str] = Field(default_factory=dict)
    budget_s: int
    duration_s: float = Field(ge=0)
    workspace: DynamicWorkspace | None = None
    exploration: AgentExplorationRecord | None = None
    explorations: tuple[AgentExplorationRecord, ...] = ()
    compiled_recipes: tuple[CompiledDynamicRecipe, ...] = ()
    replays: tuple[PristineReplay, ...] = ()
    diagnostics: tuple[str, ...] = ()
