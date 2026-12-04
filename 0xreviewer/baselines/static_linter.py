"""Standalone static-linter baseline: the deterministic rung on the capability ladder.

Wraps the static grounder as a Baseline so the harness scores it head-to-head with the
LLM judges. If this simple linter already recovers most CEM, that is a result the paper
must report (panel devil M2), not something to hide behind the fuller system.
"""

from __future__ import annotations

from .base import Baseline
from .dependencies import canonical_dependency_candidates
from ..eg.static import StaticGrounder
from ..schema import Claim, ClaimVerdict, Evidence, EvidenceKind, Submission, Verdict


class StaticLinterBaseline(Baseline):
    id = "static_linter"

    def __init__(self, grounder: StaticGrounder | None = None) -> None:
        super().__init__(backend=None)
        self._grounder = grounder or StaticGrounder()

    @property
    def backbone_id(self) -> str:
        return "static:ast"

    def judge(self, submission: Submission, claim: Claim) -> ClaimVerdict:
        candidates = canonical_dependency_candidates(claim.dependency)
        return self.judge_candidates(submission, claim, candidates)

    def judge_candidates(
        self,
        submission: Submission,
        claim: Claim,
        candidates: tuple[str, ...],
    ) -> ClaimVerdict:
        """Judge one semantic dependency from an already canonicalized alias set."""
        if not candidates:
            return ClaimVerdict(
                claim_id=claim.id,
                verdict=Verdict.INC,
                rung="static",
                evidence=(
                    Evidence(
                        kind=EvidenceKind.STATIC,
                        pointer="",
                        detail=f"no canonical static dependency candidate for {claim.dependency!r}",
                    ),
                ),
                rationale="dependency clue is not import-like enough for static reachability",
            )

        verdicts = [
            self._grounder.ground(
                submission,
                claim.model_copy(update={"dependency": candidate}),
            )
            for candidate in candidates
        ]
        for verdict in verdicts:
            if verdict.verdict is Verdict.SUP:
                return verdict
        if any(verdict.verdict is Verdict.INC for verdict in verdicts):
            tried = ", ".join(candidates)
            return ClaimVerdict(
                claim_id=claim.id,
                verdict=Verdict.INC,
                rung="static",
                evidence=(
                    Evidence(
                        kind=EvidenceKind.STATIC,
                        pointer="",
                        detail=f"no supported candidate; inconclusive candidates tried: {tried}",
                    ),
                ),
                rationale=f"no supported candidate; inconclusive candidates tried: {tried}",
            )
        if len(candidates) != 1:
            tried = ", ".join(candidates)
            detail = (
                "all inferred dependency candidates lack a reachable use, but absence cannot "
                f"establish CEM for an ambiguous claim: {tried}"
            )
            return ClaimVerdict(
                claim_id=claim.id,
                verdict=Verdict.INC,
                rung="static",
                evidence=(
                    Evidence(
                        kind=EvidenceKind.STATIC,
                        pointer="",
                        detail=detail,
                    ),
                ),
                rationale=detail,
            )
        return verdicts[0]
