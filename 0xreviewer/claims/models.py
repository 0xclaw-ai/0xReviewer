"""Typed, non-verdict contracts for Claim Router extraction and resolution."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..schema import Claim, ClaimType


_FROZEN = ConfigDict(frozen=True, extra="forbid")


class ClaimSource(str, Enum):
    PITCH = "pitch"
    README = "readme"


class ClaimRoute(str, Enum):
    PYTHON_DYNAMIC = "python_dynamic"
    JS_TS_STATIC = "js_ts_static"
    ONCHAIN = "onchain"
    MULTI_STACK = "multi_stack"
    UNRESOLVED = "unresolved"


class ResolutionStatus(str, Enum):
    UNIQUE = "unique"
    AMBIGUOUS = "ambiguous"
    UNRESOLVED = "unresolved"


class CandidateKind(str, Enum):
    DEPENDENCY = "dependency"
    DEMO_ENTRY = "demo_entry"
    CHAIN = "chain"
    ADDRESS = "address"
    TX_HASH = "tx_hash"


class ClaimSourceSpan(BaseModel):
    """An exact substring of submitter text, verified after LLM extraction."""

    model_config = _FROZEN

    source: ClaimSource
    start: int = Field(ge=0)
    end: int = Field(gt=0)
    text: str = Field(min_length=1)

    @model_validator(mode="after")
    def _consistent_offsets(self) -> ClaimSourceSpan:
        if self.end <= self.start or self.end - self.start != len(self.text):
            raise ValueError("source span offsets must exactly bound the span text")
        return self


class ClaimDraft(BaseModel):
    """Untrusted query draft produced by an LLM; never evidence or a verdict."""

    model_config = _FROZEN

    id: str
    claim_type: ClaimType
    dependency_candidates: tuple[str, ...] = ()
    demo_entry_candidates: tuple[str, ...] = ()
    chain_candidates: tuple[str, ...] = ()
    address_candidates: tuple[str, ...] = ()
    tx_hash_candidates: tuple[str, ...] = ()
    source_span: ClaimSourceSpan
    extractor_id: str


class ClaimExtraction(BaseModel):
    """Extractor output with diagnostics, but no semantic acceptance signal."""

    model_config = _FROZEN

    drafts: tuple[ClaimDraft, ...] = ()
    extractor_id: str
    response_hash: str
    dropped_items: int = Field(default=0, ge=0)
    diagnostics: tuple[str, ...] = ()


class CandidateValidation(BaseModel):
    """Deterministic mapping result for one proposed candidate."""

    model_config = _FROZEN

    candidate: str
    kind: CandidateKind
    validated: bool
    stack: str | None = None
    proposed_as: tuple[str, ...] = ()
    sources: tuple[str, ...] = ()
    pointers: tuple[str, ...] = ()
    provenance_trusted: bool = False


class ResolvedClaim(BaseModel):
    """A draft plus deterministic routing facts; still not a claim verdict."""

    model_config = _FROZEN

    draft: ClaimDraft
    route: ClaimRoute
    stack_primary: str
    stacks: tuple[str, ...] = ()
    dependency_resolution: ResolutionStatus
    dependency_validations: tuple[CandidateValidation, ...] = ()
    demo_entry_validations: tuple[CandidateValidation, ...] = ()
    chain_validations: tuple[CandidateValidation, ...] = ()
    address_validations: tuple[CandidateValidation, ...] = ()
    tx_hash_validations: tuple[CandidateValidation, ...] = ()
    cem_eligible: bool = False
    negative_dependency: str | None = None
    explicit_demo_entry: str | None = None
    diagnostics: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _guard_negative_path(self) -> ResolvedClaim:
        dependencies = _validated_candidates(self.dependency_validations)
        entries = _validated_candidates(self.demo_entry_validations)
        if self.cem_eligible:
            valid_route = self.route in {
                ClaimRoute.PYTHON_DYNAMIC,
                ClaimRoute.JS_TS_STATIC,
            }
            if (
                not valid_route
                or self.dependency_resolution is not ResolutionStatus.UNIQUE
                or len(dependencies) != 1
                or len(entries) != 1
                or self.negative_dependency != dependencies[0]
                or self.explicit_demo_entry != entries[0]
            ):
                raise ValueError(
                    "CEM eligibility requires one validated dependency and one explicit entry"
                )
        elif self.negative_dependency is not None:
            raise ValueError("negative dependency must be absent when CEM path is disabled")
        return self

    @property
    def validated_dependencies(self) -> tuple[str, ...]:
        return _validated_candidates(self.dependency_validations)

    @property
    def validated_demo_entries(self) -> tuple[str, ...]:
        return _validated_candidates(self.demo_entry_validations)

    @property
    def validated_addresses(self) -> tuple[str, ...]:
        return _validated_candidates(self.address_validations)

    @property
    def validated_tx_hashes(self) -> tuple[str, ...]:
        return _validated_candidates(self.tx_hash_validations)

    def claims_for_positive_observation(self) -> tuple[Claim, ...]:
        """Materialize candidates that may become SUP only after an EG observation."""
        demo_anchor = self.explicit_demo_entry
        return tuple(
            Claim(
                id=f"{self.draft.id}:candidate:{index}",
                type=self.draft.claim_type,
                dependency=dependency,
                text=self.draft.source_span.text,
                demo_anchor=demo_anchor,
            )
            for index, dependency in enumerate(self.validated_dependencies, start=1)
        )

    def claim_for_negative_path(self) -> Claim | None:
        """Return one claim only when deterministic resolution permits a CEM path."""
        if not self.cem_eligible or not self.negative_dependency or not self.explicit_demo_entry:
            return None
        return Claim(
            id=self.draft.id,
            type=self.draft.claim_type,
            dependency=self.negative_dependency,
            text=self.draft.source_span.text,
            demo_anchor=self.explicit_demo_entry,
        )


def _validated_candidates(validations: tuple[CandidateValidation, ...]) -> tuple[str, ...]:
    out: list[str] = []
    for validation in validations:
        if validation.validated and validation.candidate not in out:
            out.append(validation.candidate)
    return tuple(out)
