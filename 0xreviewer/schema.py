"""The single verdict schema every judge and baseline emits.

One schema + one harness is the architectural spine (see tasks/todo.md): it is what
lets every capability-ladder baseline be compared under one backbone, and what keeps
the flagship gate-swap an honest isolation rather than an apples-to-oranges comparison.
"""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, ConfigDict, Field


class ClaimType(str, Enum):
    ML_MODEL = "ml_model"
    SDK = "sdk"
    ONCHAIN_CONTRACT = "onchain_contract"
    CAPABILITY = "capability"
    DEPLOYMENT = "deployment"


class Verdict(str, Enum):
    """Per-claim verdict. The whole system decides only this; an LLM never labels it."""

    SUP = "sup"   # the claimed dependency IS invoked on the demonstrated path
    CEM = "cem"   # claim execution mismatch: named but never invoked
    PART = "part"  # partially supported / mixed evidence
    INC = "inc"   # inconclusive: insufficient evidence to decide


class EvidenceKind(str, Enum):
    TEXT = "text"          # a quoted span (weakest; text-only judges)
    FILE_LINE = "file_line"
    STATIC = "static"      # static reachability
    DYNAMIC = "dynamic"    # runtime coverage
    TRACE_SPAN = "trace_span"
    ONCHAIN = "onchain"
    TX_HASH = "tx_hash"    # strongest; on-chain invocation
    ATOMIC = "atomic"      # structured evidence-plan observation / assessment


_FROZEN = ConfigDict(frozen=True, extra="forbid")


class Claim(BaseModel):
    model_config = _FROZEN

    id: str
    type: ClaimType
    dependency: str                 # the named dependency (model / SDK / contract / ...)
    text: str                       # the raw claim sentence
    demo_anchor: str | None = None  # where it should be exercised on the demonstrated path


class Evidence(BaseModel):
    model_config = _FROZEN

    kind: EvidenceKind
    pointer: str                    # file:line / tx hash / trace span / quoted text
    detail: str | None = None


class ClaimVerdict(BaseModel):
    model_config = _FROZEN

    claim_id: str
    verdict: Verdict
    evidence: tuple[Evidence, ...] = ()
    rung: str | None = None         # modality that decided: onchain > dynamic > static > text
    rationale: str | None = None


class Submission(BaseModel):
    # Not frozen: it carries a mutable `meta` dict, so a frozen contract would be a false
    # promise (mutable-in-place and unhashable). Treated as read-only by convention.
    model_config = ConfigDict(extra="forbid")

    id: str
    pitch: str = ""
    readme: str = ""
    repo_path: str | None = None
    claims: tuple[Claim, ...] = ()
    meta: dict = Field(default_factory=dict)


class ResultRow(BaseModel):
    """One flat, JSONL-serializable row: one claim judged by one baseline under one backbone."""

    model_config = ConfigDict(extra="forbid")

    submission_id: str
    claim_id: str
    judge_id: str
    backbone_id: str
    prompt_hash: str
    verdict: Verdict
    rung: str | None = None
    evidence: tuple[Evidence, ...] = ()
    rationale: str | None = None

    def to_jsonl(self) -> str:
        return self.model_dump_json()

    @classmethod
    def from_jsonl(cls, line: str) -> ResultRow:
        return cls.model_validate_json(line)
