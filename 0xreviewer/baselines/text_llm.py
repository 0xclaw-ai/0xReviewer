"""T1: a text-only language-model judge over the pitch and README.

This is a NON-executing baseline. It reads the submission and guesses; it never runs
the code. The paper's flat-curve claim is that even stronger non-executing tiers cannot
separate CEM from honest work, so this tier is a fair, claim-conditioned opponent.
"""

from __future__ import annotations

import re
from pathlib import Path

from .base import Baseline
from ..harness.backends import LLMBackend
from ..schema import (
    Claim,
    ClaimVerdict,
    Evidence,
    EvidenceKind,
    Submission,
    Verdict,
)

_PROMPT = (Path(__file__).parent / "prompts" / "text_llm.txt").read_text(encoding="utf-8")


_VERDICT_TOKEN = re.compile(r"\b(sup|cem|part|inc)\b")


def parse_verdict(text: str) -> Verdict:
    """Verdict token on the first non-empty line (whole-word); else scan the whole output;
    else INC. Whole-word matching stops 'not supported' from reading as SUP."""
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        match = _VERDICT_TOKEN.search(stripped.lower())
        if match:
            return Verdict(match.group(1))
        break
    match = _VERDICT_TOKEN.search(text.lower())
    return Verdict(match.group(1)) if match else Verdict.INC


class TextLLMJudge(Baseline):
    id = "t1_text_llm"

    def __init__(self, backend: LLMBackend) -> None:
        super().__init__(backend)
        self.prompt_template = _PROMPT

    def judge(self, submission: Submission, claim: Claim) -> ClaimVerdict:
        prompt = _PROMPT.format(
            pitch=submission.pitch,
            readme=submission.readme,
            dependency=claim.dependency,
            claim=claim.text,
        )
        out = self.backend.complete(prompt)
        return ClaimVerdict(
            claim_id=claim.id,
            verdict=parse_verdict(out),
            rung="text",
            evidence=(
                Evidence(kind=EvidenceKind.TEXT, pointer="pitch+readme", detail=out[:500]),
            ),
            rationale=out[:500],
        )
