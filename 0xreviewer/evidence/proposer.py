"""LLM proposal/decomposition for evidence drafts; compilation remains deterministic."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .models import (
    EvidenceAtomDraft,
    EvidenceDimension,
    EvidencePlanDraft,
    EvidenceVariant,
)
from ..harness.backends import LLMBackend
from ..schema import Claim


_PROMPT_DIR = Path(__file__).with_name("prompts")
_MAX_ATOMS = 24


class _AtomPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dimension: EvidenceDimension
    predicate: str = Field(min_length=1, max_length=500)
    probe_template: str = Field(min_length=1, max_length=100)
    target: str = Field(min_length=1, max_length=500)
    pass_condition: str = Field(min_length=1, max_length=500)
    fail_condition: str = Field(min_length=1, max_length=500)
    target_defects: tuple[str, ...] = ()
    estimated_cost: int = Field(default=1, ge=1, le=100)


class EvidenceDraftProposer:
    """Propose query plans only; every output must pass EvidencePlanCompiler."""

    def __init__(self, backend: LLMBackend, *, prompt_dir: str | Path = _PROMPT_DIR) -> None:
        self.backend = backend
        self.prompt_dir = Path(prompt_dir)

    def propose_initial(
        self,
        claim: Claim,
        *,
        sample_summaries: tuple[str, ...] = (),
    ) -> EvidencePlanDraft:
        response = self.backend.complete(
            self._render(
                "initial.txt",
                {
                    "claim": claim.model_dump(mode="json"),
                    "sample_summaries": list(sample_summaries),
                },
            )
        )
        atoms = self._parse_atoms(response, namespace=claim.id)
        return EvidencePlanDraft(
            claim_id=claim.id,
            atoms=atoms,
            proposer_id=self.backend.id,
            source_span=claim.text,
        )

    def decompose(
        self,
        atom: EvidenceAtomDraft,
        variants: tuple[EvidenceVariant, ...],
    ) -> tuple[EvidenceAtomDraft, ...]:
        observations = [
            {
                "defect_type": variant.defect_type,
                "gold": variant.gold.value,
                "outcome": (
                    variant.outcome_for(atom.id).value
                    if variant.outcome_for(atom.id) is not None
                    else "missing"
                ),
                "variant_id": variant.id,
            }
            for variant in variants
        ]
        response = self.backend.complete(
            self._render(
                "decompose.txt",
                {
                    "current_atom": atom.model_dump(mode="json"),
                    "variant_observations": observations,
                },
            )
        )
        return self._parse_atoms(response, namespace=atom.id)

    def _render(self, name: str, payload: dict[str, Any]) -> str:
        template = (self.prompt_dir / name).read_text(encoding="utf-8")
        return template.replace("{{INPUT_JSON}}", json.dumps(payload, ensure_ascii=False))

    def _parse_atoms(self, response: str, *, namespace: str) -> tuple[EvidenceAtomDraft, ...]:
        parsed = _json_object(response)
        raw_atoms = parsed.get("atoms")
        if not isinstance(raw_atoms, list):
            raise ValueError("evidence proposer response must contain an atoms list")
        atoms: list[EvidenceAtomDraft] = []
        seen: set[str] = set()
        for index, raw in enumerate(raw_atoms[:_MAX_ATOMS]):
            try:
                payload = _AtomPayload.model_validate(raw)
            except ValidationError as exc:
                raise ValueError(f"invalid evidence atom proposal at index {index}: {exc}") from exc
            atom_id = _atom_id(namespace, payload)
            if atom_id in seen:
                continue
            seen.add(atom_id)
            atoms.append(
                EvidenceAtomDraft(
                    id=atom_id,
                    dimension=payload.dimension,
                    predicate=payload.predicate,
                    probe_template=payload.probe_template,
                    target=payload.target,
                    pass_condition=payload.pass_condition,
                    fail_condition=payload.fail_condition,
                    target_defects=payload.target_defects,
                    estimated_cost=payload.estimated_cost,
                )
            )
        return tuple(atoms)


def _json_object(response: str) -> dict[str, Any]:
    text = response.strip()
    if text.startswith("```"):
        first_newline = text.find("\n")
        last_fence = text.rfind("```")
        if first_newline >= 0 and last_fence > first_newline:
            text = text[first_newline + 1 : last_fence].strip()
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("evidence proposer response did not contain a JSON object")
    try:
        parsed = json.loads(text[start : end + 1])
    except json.JSONDecodeError as exc:
        raise ValueError(f"evidence proposer response was invalid JSON: {exc.msg}") from exc
    if not isinstance(parsed, dict):
        raise ValueError("evidence proposer response JSON must be an object")
    return parsed


def _atom_id(namespace: str, payload: _AtomPayload) -> str:
    material = json.dumps(payload.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(f"{namespace}|{material}".encode("utf-8")).hexdigest()[:12]
    return f"atom:{digest}"
