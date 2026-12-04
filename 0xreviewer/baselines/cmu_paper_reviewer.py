"""CMU Paper Reviewer-style adaptation for atomic CEM classification.

This is an explicit task adaptation, not a native reproduction.  It preserves
the released review workflow's focused request, atomic issue, quoted evidence,
and concrete-action structure while changing the target task and output schema.

Upstream project: https://github.com/prometheus-eval/cmu-paper-reviewer
Upstream paper: https://arxiv.org/abs/2605.20668
Upstream license: Apache-2.0
"""

from __future__ import annotations

from pathlib import Path

from .base import Baseline
from .metadata_llm import metadata_context
from .readonly_agent import build_readonly_repo_context
from .text_llm import parse_verdict
from ..harness.backends import LLMBackend
from ..schema import Claim, ClaimVerdict, Evidence, EvidenceKind, Submission, Verdict


_PROMPT_DIR = Path(__file__).parent / "prompts"
_REVIEW_PROMPT = (_PROMPT_DIR / "cmu_reviewer_cem_review.txt").read_text(
    encoding="utf-8"
)
_DECIDE_PROMPT = (_PROMPT_DIR / "cmu_reviewer_cem_decide.txt").read_text(
    encoding="utf-8"
)

_MAX_FILES = 64
_MAX_FILE_CHARS = 6000
_MAX_TOTAL_CHARS = 120000


class CMUPaperReviewerCEMAdapter(Baseline):
    """Focused evidence review followed by an atomic claim decision."""

    id = "cmu_paper_reviewer_cem_adapter"

    def __init__(self, backend: LLMBackend) -> None:
        super().__init__(backend)
        self.prompt_template = _REVIEW_PROMPT + "\n" + _DECIDE_PROMPT

    def judge(self, submission: Submission, claim: Claim) -> ClaimVerdict:
        context = build_readonly_repo_context(
            submission,
            claim,
            max_files=_MAX_FILES,
            max_file_chars=_MAX_FILE_CHARS,
            max_total_chars=_MAX_TOTAL_CHARS,
        )
        if not context.files:
            detail = "no repository or trajectory artifact is available to the reviewer"
            return ClaimVerdict(
                claim_id=claim.id,
                verdict=Verdict.INC,
                rung="cmu-paper-reviewer-adapter",
                evidence=(
                    Evidence(
                        kind=EvidenceKind.TEXT,
                        pointer="repo_context",
                        detail=detail,
                    ),
                ),
                rationale=detail,
            )

        fields = {
            "metadata": metadata_context(submission),
            "pitch": submission.pitch,
            "readme": submission.readme,
            "claim_type": claim.type.value,
            "dependency": claim.dependency,
            "demo_anchor": claim.demo_anchor or "not supplied",
            "claim": claim.text,
        }
        review = self.backend.complete(
            _REVIEW_PROMPT.format(**fields, repo_context=context.text)
        )
        decision = self.backend.complete(
            _DECIDE_PROMPT.format(**fields, review=review[:16000])
        )
        verdict = parse_verdict(decision)
        return ClaimVerdict(
            claim_id=claim.id,
            verdict=verdict,
            rung="cmu-paper-reviewer-cem-adapter",
            evidence=(
                Evidence(
                    kind=EvidenceKind.TEXT,
                    pointer="cmu_paper_reviewer_cem_adapter",
                    detail=(
                        "explicit CMU Paper Reviewer-style task adaptation; "
                        f"read {len(context.files)} files"
                        f"{' with bounded truncation' if context.truncated else ''}; "
                        f"review={review[:260]}; decision={decision[:260]}"
                    ),
                ),
            ),
            rationale=decision[:500],
        )

