"""Harness wrapper for the E2B-style dynamic smoke runner."""

from __future__ import annotations

from .base import Baseline
from ..eg.sandbox_smoke import SandboxSmokeGrounder
from ..schema import Claim, ClaimVerdict, Submission


class SandboxSmokeBaseline(Baseline):
    id = "sandbox_smoke"

    def __init__(self, grounder: SandboxSmokeGrounder | None = None) -> None:
        super().__init__(backend=None)
        self._grounder = grounder or SandboxSmokeGrounder()

    @property
    def backbone_id(self) -> str:
        return self._grounder.backbone_id

    def judge(self, submission: Submission, claim: Claim) -> ClaimVerdict:
        return self._grounder.ground(submission, claim)
