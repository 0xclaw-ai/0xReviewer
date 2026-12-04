"""Allowlisted LLM probe proposal for the M5 comparison experiment.

The model sees mining misses and frozen candidate descriptions, then ranks the candidates and
emits a non-authoritative specificity opinion.  It cannot create executable code, emit a project
verdict, or accept a probe.  A strict parser/allowlist compiler rejects malformed or unknown IDs.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from ..bench.dataset import BenchRecord
from ..harness.backends import LLMBackend


class ProbeCandidateDescription(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    probe_id: str
    description: str


class ProposedProbe(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    probe_id: str
    opinion_score: float = Field(ge=0.0, le=1.0)
    rationale: str = Field(min_length=1, max_length=1000)


class ProbeProposalReceipt(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = "gate-swap-proposal-v1"
    proposer_id: str
    prompt_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    raw_response_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    candidate_registry_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    mining_record_ids: tuple[str, ...]
    proposed: tuple[ProposedProbe, ...]
    raw_response: str

    @property
    def proposed_ids(self) -> tuple[str, ...]:
        return tuple(item.probe_id for item in self.proposed)

    @property
    def opinion_scores(self) -> dict[str, float]:
        return {item.probe_id: item.opinion_score for item in self.proposed}


class LLMProbeProposer:
    """Rank a frozen allowlist once; all gate arms consume the same persisted receipt."""

    def __init__(self, backend: LLMBackend, *, max_source_chars: int = 6000) -> None:
        self.backend = backend
        self.max_source_chars = max_source_chars

    def propose(
        self,
        misses: Sequence[BenchRecord],
        candidates: Sequence[ProbeCandidateDescription],
        *,
        candidate_budget: int,
    ) -> ProbeProposalReceipt:
        if candidate_budget < 1:
            raise ValueError("candidate_budget must be positive")
        if not misses:
            raise ValueError("probe proposal requires at least one mining miss")
        ids = tuple(item.probe_id for item in candidates)
        if not ids or len(ids) != len(set(ids)):
            raise ValueError("candidate registry must contain unique non-empty probe ids")
        registry_payload = [item.model_dump(mode="json") for item in candidates]
        registry_sha256 = _sha256_json(registry_payload)
        prompt = self._prompt(misses, candidates)
        raw = self.backend.complete(prompt)
        parsed = _parse_response(raw, expected_ids=set(ids))
        proposed = tuple(parsed[: min(candidate_budget, len(parsed))])
        return ProbeProposalReceipt(
            proposer_id=self.backend.id,
            prompt_sha256=hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            raw_response_sha256=hashlib.sha256(raw.encode("utf-8")).hexdigest(),
            candidate_registry_sha256=registry_sha256,
            mining_record_ids=tuple(record.id for record in misses),
            proposed=proposed,
            raw_response=raw,
        )

    def _prompt(
        self,
        misses: Sequence[BenchRecord],
        candidates: Sequence[ProbeCandidateDescription],
    ) -> str:
        miss_payload = [
            {
                "record_id": record.id,
                "claim": record.claim.text,
                "dependency": record.claim.dependency,
                "source_excerpt": _source_excerpt(record, self.max_source_chars),
            }
            for record in misses
        ]
        candidate_payload = [item.model_dump(mode="json") for item in candidates]
        return (
            "You are an untrusted probe proposer for a controlled detector experiment. "
            "You must not output SUP/CEM/PART/INC, label a project, or decide whether a probe is "
            "accepted. Rank every allowlisted candidate exactly once using mining misses only. "
            "opinion_score is your estimate in [0,1] that the rule is dependency-bound, "
            "path-specific, contribution-sensitive, auditable, and unlikely to create false "
            "accusations. Return JSON only: "
            '{"candidates":[{"probe_id":"...","opinion_score":0.0,'
            '"rationale":"..."}]}.\n'
            "MINING_MISSES="
            + json.dumps(miss_payload, ensure_ascii=False, sort_keys=True)
            + "\nCANDIDATE_REGISTRY="
            + json.dumps(candidate_payload, ensure_ascii=False, sort_keys=True)
        )


def _source_excerpt(record: BenchRecord, max_chars: int) -> str:
    root = Path(record.repo_path)
    chunks: list[str] = []
    remaining = max_chars
    for path in sorted(root.rglob("*.py")):
        if remaining <= 0:
            break
        text = path.read_text(encoding="utf-8", errors="replace")
        rel = path.relative_to(root).as_posix()
        chunk = f"[{rel}]\n{text}"[:remaining]
        chunks.append(chunk)
        remaining -= len(chunk)
    return "\n\n".join(chunks)


def _parse_response(raw: str, *, expected_ids: set[str]) -> list[ProposedProbe]:
    match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    try:
        payload = json.loads(match.group(0) if match else raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"probe proposer returned invalid JSON: {exc.msg}") from exc
    rows = payload.get("candidates") if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        raise ValueError("probe proposer response must contain a candidates list")
    proposed = [ProposedProbe.model_validate(item) for item in rows]
    ids = [item.probe_id for item in proposed]
    if len(ids) != len(set(ids)):
        raise ValueError("probe proposer returned duplicate probe ids")
    if set(ids) != expected_ids:
        missing = sorted(expected_ids - set(ids))
        unknown = sorted(set(ids) - expected_ids)
        raise ValueError(f"probe proposer allowlist mismatch; missing={missing}, unknown={unknown}")
    return proposed


def _sha256_json(value: object) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
