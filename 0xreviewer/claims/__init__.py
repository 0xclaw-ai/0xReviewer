"""Claim extraction and deterministic candidate resolution."""

from .extractor import ClaimDraftExtractor
from .models import (
    CandidateKind,
    CandidateValidation,
    ClaimDraft,
    ClaimExtraction,
    ClaimRoute,
    ClaimSource,
    ClaimSourceSpan,
    ResolutionStatus,
    ResolvedClaim,
)
from .resolver import DeterministicClaimResolver
from .router import ClaimRouter, ClaimRoutingResult

__all__ = [
    "CandidateKind",
    "CandidateValidation",
    "ClaimDraft",
    "ClaimDraftExtractor",
    "ClaimExtraction",
    "ClaimRoute",
    "ClaimRouter",
    "ClaimRoutingResult",
    "ClaimSource",
    "ClaimSourceSpan",
    "DeterministicClaimResolver",
    "ResolutionStatus",
    "ResolvedClaim",
]
