"""Deterministic JS/TS static baseline wrapper."""

from __future__ import annotations

from .base import Baseline
from .dependencies import canonical_js_dependency_candidates
from ..eg.js_static import JSStaticGrounder
from ..schema import Claim, ClaimVerdict, Evidence, EvidenceKind, Submission, Verdict


class JSStaticBaseline(Baseline):
    id = "js_ts_static"

    def __init__(self, grounder: JSStaticGrounder | None = None) -> None:
        super().__init__(backend=None)
        self._grounder = grounder or JSStaticGrounder()

    @property
    def backbone_id(self) -> str:
        return self._grounder.backbone_id

    def judge(self, submission: Submission, claim: Claim) -> ClaimVerdict:
        candidates = canonical_js_dependency_candidates(claim.dependency)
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
                        detail=f"no canonical JS/TS dependency candidate for {claim.dependency!r}",
                    ),
                ),
                rationale="dependency clue is not package-like enough for JS/TS static reachability",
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
                        detail=f"no supported JS/TS candidate; inconclusive candidates tried: {tried}",
                    ),
                ),
                rationale=f"no supported JS/TS candidate; inconclusive candidates tried: {tried}",
            )
        if len(candidates) != 1:
            tried = ", ".join(candidates)
            detail = (
                "all inferred JS/TS dependency candidates lack a use, but absence cannot "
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
