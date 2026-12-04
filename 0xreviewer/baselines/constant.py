"""Deterministic constant references for interpreting imbalanced evaluations."""

from __future__ import annotations

from .base import Baseline
from ..schema import Claim, ClaimVerdict, Submission, Verdict


class AlwaysSupBaseline(Baseline):
    """Predict SUP for every claim as an explicit class-prior reference."""

    id = "always_sup"

    @property
    def backbone_id(self) -> str:
        return "constant:always-sup"

    def judge(self, submission: Submission, claim: Claim) -> ClaimVerdict:
        del submission
        return ClaimVerdict(
            claim_id=claim.id,
            verdict=Verdict.SUP,
            rung="constant-reference",
            rationale="Constant SUP reference; no repository or label is consulted.",
        )
