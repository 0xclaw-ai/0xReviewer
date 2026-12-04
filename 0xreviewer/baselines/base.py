"""Baseline interface: a claim-conditioned judge that emits one ClaimVerdict."""

from __future__ import annotations

from abc import ABC, abstractmethod

from ..harness.backends import LLMBackend
from ..schema import Claim, ClaimVerdict, Submission


class Baseline(ABC):
    id: str = "baseline"
    prompt_template: str | None = None

    def __init__(self, backend: LLMBackend | None = None) -> None:
        self.backend = backend

    @property
    def backbone_id(self) -> str:
        """What produced the verdict, for reproducibility: LLM baselines report their
        backend; deterministic baselines override this (e.g. ``static:ast``)."""
        return self.backend.id if self.backend is not None else "deterministic"

    @abstractmethod
    def judge(self, submission: Submission, claim: Claim) -> ClaimVerdict:
        """Is ``claim.dependency`` genuinely invoked on the demonstrated path?"""
