"""Deterministic on-chain EG baseline wrapper."""

from __future__ import annotations

from .base import Baseline
from ..eg.onchain import OnchainGrounder
from ..schema import Claim, ClaimVerdict, Submission


class OnchainOracleBaseline(Baseline):
    id = "onchain_oracle"

    def __init__(self, grounder: OnchainGrounder | None = None) -> None:
        super().__init__(backend=None)
        self._grounder = grounder or OnchainGrounder()

    @property
    def backbone_id(self) -> str:
        return self._grounder.backbone_id

    def judge(self, submission: Submission, claim: Claim) -> ClaimVerdict:
        return self._grounder.ground(submission, claim)
