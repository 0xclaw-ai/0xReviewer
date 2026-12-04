"""Claim Router composition: LLM drafts followed by deterministic resolution."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from .extractor import ClaimDraftExtractor
from .models import ClaimExtraction, ResolvedClaim
from .resolver import DeterministicClaimResolver
from ..schema import Submission


class ClaimRoutingResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    submission_id: str
    extraction: ClaimExtraction
    resolved_claims: tuple[ResolvedClaim, ...] = ()

    @property
    def cem_ready_claims(self) -> tuple[ResolvedClaim, ...]:
        return tuple(claim for claim in self.resolved_claims if claim.cem_eligible)


class ClaimRouter:
    """Compose untrusted language extraction with deterministic repository resolution."""

    def __init__(
        self,
        extractor: ClaimDraftExtractor,
        resolver: DeterministicClaimResolver | None = None,
    ) -> None:
        self.extractor = extractor
        self.resolver = resolver or DeterministicClaimResolver()

    def route(self, submission: Submission) -> ClaimRoutingResult:
        extraction = self.extractor.extract(submission)
        resolved = self.resolver.resolve_many(submission, extraction.drafts)
        return ClaimRoutingResult(
            submission_id=submission.id,
            extraction=extraction,
            resolved_claims=resolved,
        )
