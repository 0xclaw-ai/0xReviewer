"""T2: a metadata-only language-model baseline.

This is a NON-executing baseline. It can inspect project metadata and claim text, but it
does not read repository files or run code. Like T1, it is an opponent in the flat-curve
experiment, not an invocation-grounded verdict source.
"""

from __future__ import annotations

from pathlib import Path

from .base import Baseline
from .text_llm import parse_verdict
from ..harness.backends import LLMBackend
from ..schema import Claim, ClaimVerdict, Evidence, EvidenceKind, Submission

_PROMPT = (Path(__file__).parent / "prompts" / "metadata_llm.txt").read_text(encoding="utf-8")

_METADATA_KEYS = (
    "source",
    "project",
    "event",
    "award_status",
    "project_url",
    "repo_url",
    "repo_status",
    "split",
)


class MetadataLLMJudge(Baseline):
    id = "t2_metadata"

    def __init__(self, backend: LLMBackend) -> None:
        super().__init__(backend)
        self.prompt_template = _PROMPT

    def judge(self, submission: Submission, claim: Claim) -> ClaimVerdict:
        prompt = _PROMPT.format(
            metadata=metadata_context(submission),
            pitch=submission.pitch,
            claim_type=claim.type.value,
            dependency=claim.dependency,
            claim=claim.text,
            demo_anchor=claim.demo_anchor or "not provided",
        )
        out = self.backend.complete(prompt)
        return ClaimVerdict(
            claim_id=claim.id,
            verdict=parse_verdict(out),
            rung="metadata",
            evidence=(Evidence(kind=EvidenceKind.TEXT, pointer="metadata", detail=out[:500]),),
            rationale=out[:500],
        )


def metadata_context(submission: Submission) -> str:
    """Stable metadata text for prompt hashing/reproducible baseline inputs."""
    lines: list[str] = []
    for key in _METADATA_KEYS:
        value = submission.meta.get(key)
        if value not in (None, ""):
            lines.append(f"{key}: {value}")
    if submission.repo_path:
        lines.append("repo_path_available: yes")
    else:
        lines.append("repo_path_available: no")
    return "\n".join(lines) if lines else "no metadata provided"
