"""0xReviewer: invocation-grounded review and self-improvement for claimed dependencies."""

from .schema import (
    Claim,
    ClaimType,
    ClaimVerdict,
    Evidence,
    EvidenceKind,
    ResultRow,
    Submission,
    Verdict,
)

__version__ = "0.0.1"

__all__ = [
    "Claim",
    "ClaimType",
    "ClaimVerdict",
    "Evidence",
    "EvidenceKind",
    "ResultRow",
    "Submission",
    "Verdict",
    "__version__",
]
