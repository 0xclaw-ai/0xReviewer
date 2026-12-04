"""One bounded LLM call that selects indexed Python E2B evidence queries."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .models import (
    AgenticClaimPlanDraft,
    AgenticPlanDraft,
    PlannerDependencyCandidate,
    PythonProjectIndex,
)
from ..claims.models import ResolvedClaim
from ..harness.backends import LLMBackend


_PROMPT_PATH = Path(__file__).with_name("prompts") / "e2b_plan.txt"


class _ClaimPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claim_id: str
    dependency_candidate_id: str


class _PlanPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    primary_action_candidate_id: str
    claims: tuple[_ClaimPayload, ...] = Field(min_length=1, max_length=3)
    selection_reason: str = Field(default="", max_length=500)


class AgenticEvidencePlanner:
    """LLM chooses only candidate IDs and allowlisted fact shapes, never executable code."""

    def __init__(self, backend: LLMBackend, *, prompt_path: str | Path = _PROMPT_PATH) -> None:
        self.backend = backend
        self.prompt_path = Path(prompt_path)

    def propose(
        self,
        submission_id: str,
        *,
        index: PythonProjectIndex,
        resolved_claims: tuple[ResolvedClaim, ...],
        dependencies: tuple[PlannerDependencyCandidate, ...],
    ) -> AgenticPlanDraft:
        payload = {
            "submission_id": submission_id,
            "entries": [item.model_dump(mode="json") for item in index.entries[:20]],
            "actions": [item.model_dump(mode="json") for item in index.actions[:20]],
            "manifests": list(index.manifests),
            "imports": [item.model_dump(mode="json") for item in index.imports[:100]],
            "code_snippets": [item.model_dump(mode="json") for item in index.snippets[:20]],
            "inferred_setup_packages": [
                item.model_dump(mode="json") for item in index.inferred_packages[:20]
            ],
            "claims": [
                {
                    "claim_id": item.draft.id,
                    "claim_type": item.draft.claim_type.value,
                    "source_quote": item.draft.source_span.text,
                    "route": item.route.value,
                    "dependency_candidates": [
                        candidate.model_dump(mode="json")
                        for candidate in dependencies
                        if candidate.claim_id == item.draft.id
                    ],
                }
                for item in resolved_claims[:3]
            ],
        }
        template = self.prompt_path.read_text(encoding="utf-8")
        response = self.backend.complete(
            template.replace("{{INPUT_JSON}}", json.dumps(payload, ensure_ascii=False))
        )
        parsed = _json_object(response)
        try:
            proposed = _PlanPayload.model_validate(parsed)
        except ValidationError as exc:
            raise ValueError(f"invalid agentic plan response: {exc}") from exc
        return AgenticPlanDraft(
            primary_action_candidate_id=proposed.primary_action_candidate_id,
            claims=tuple(
                AgenticClaimPlanDraft(
                    claim_id=item.claim_id,
                    dependency_candidate_id=item.dependency_candidate_id,
                    atoms=(),
                )
                for item in proposed.claims
            ),
            selection_reason=proposed.selection_reason,
            planner_id=self.backend.id,
        )


def _json_object(response: str) -> dict:
    text = response.strip()
    if text.startswith("```"):
        first_newline = text.find("\n")
        last_fence = text.rfind("```")
        if first_newline >= 0 and last_fence > first_newline:
            text = text[first_newline + 1 : last_fence].strip()
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("agentic planner response did not contain a JSON object")
    parsed = json.loads(text[start : end + 1])
    if not isinstance(parsed, dict):
        raise ValueError("agentic planner response must be a JSON object")
    return parsed
