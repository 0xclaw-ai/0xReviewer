"""Untrusted LLM query planning for deterministic repository evidence search."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ..harness.backends import LLMBackend
from ..schema import Claim, Submission


_PROMPT_PATH = Path(__file__).with_name("prompts") / "evidence_query.txt"
_REFINE_PROMPT_PATH = Path(__file__).with_name("prompts") / "evidence_query_refine.txt"
_MAX_ATOMS = 16
_MAX_ALIASES = 12
_MAX_VALUE_CHARS = 160
_GENERIC_ALIASES = {
    "agent",
    "ai",
    "api",
    "app",
    "application",
    "backend",
    "blockchain",
    "code",
    "contract",
    "data",
    "frontend",
    "integration",
    "library",
    "model",
    "network",
    "protocol",
    "sdk",
    "service",
    "tool",
}


class EvidenceQueryAtom(BaseModel):
    """A semantic atom plus search aliases; neither fields nor aliases are evidence."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(min_length=1, max_length=_MAX_VALUE_CHARS)
    aliases: tuple[str, ...] = ()


class EvidenceQueryReceipt(BaseModel):
    """Auditable proposal receipt without a verdict or acceptance signal."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    planner_id: str
    prompt_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    response_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    refinement_prompt_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    refinement_response_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    atoms: tuple[EvidenceQueryAtom, ...] = ()
    diagnostics: tuple[str, ...] = ()


class _AtomPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    aliases: tuple[str, ...] = ()


class EvidenceQueryPlanner:
    """Ask an LLM for code-search vocabulary only; deterministic code validates every alias."""

    def __init__(
        self,
        backend: LLMBackend,
        *,
        prompt_path: str | Path = _PROMPT_PATH,
        refine_prompt_path: str | Path = _REFINE_PROMPT_PATH,
        max_readme_chars: int = 16000,
    ) -> None:
        self.backend = backend
        self.prompt_path = Path(prompt_path)
        self.refine_prompt_path = Path(refine_prompt_path)
        self.max_readme_chars = max_readme_chars

    def plan(self, submission: Submission, claim: Claim) -> EvidenceQueryReceipt:
        prompt = self._prompt(submission, claim)
        raw = self.backend.complete(prompt)
        prompt_sha256 = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        response_sha256 = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        payload, diagnostic = _parse_json_object(raw)
        if payload is None:
            return EvidenceQueryReceipt(
                planner_id=self.backend.id,
                prompt_sha256=prompt_sha256,
                response_sha256=response_sha256,
                diagnostics=(diagnostic,),
            )

        rows = payload.get("atoms")
        if not isinstance(rows, list):
            return EvidenceQueryReceipt(
                planner_id=self.backend.id,
                prompt_sha256=prompt_sha256,
                response_sha256=response_sha256,
                diagnostics=("response field 'atoms' must be a list",),
            )

        atoms, diagnostics = _parse_atoms(rows)
        refinement_prompt_sha256: str | None = None
        refinement_response_sha256: str | None = None
        if atoms and submission.repo_path:
            from .repository_query import build_atom_repository_context

            repository_context = build_atom_repository_context(submission, tuple(atoms))
            if repository_context:
                refinement_prompt = self._refinement_prompt(atoms, repository_context)
                refinement_raw = self.backend.complete(refinement_prompt)
                refinement_prompt_sha256 = hashlib.sha256(
                    refinement_prompt.encode("utf-8")
                ).hexdigest()
                refinement_response_sha256 = hashlib.sha256(
                    refinement_raw.encode("utf-8")
                ).hexdigest()
                refinement_payload, refinement_diagnostic = _parse_json_object(refinement_raw)
                refinement_rows = (
                    refinement_payload.get("atoms")
                    if refinement_payload is not None
                    else None
                )
                if isinstance(refinement_rows, list):
                    refined, refinement_diagnostics = _parse_atoms(refinement_rows)
                    if refined:
                        atoms = refined
                    diagnostics.extend(f"refinement: {item}" for item in refinement_diagnostics)
                else:
                    diagnostics.append(
                        f"refinement ignored: {refinement_diagnostic or 'atoms must be a list'}"
                    )

        return EvidenceQueryReceipt(
            planner_id=self.backend.id,
            prompt_sha256=prompt_sha256,
            response_sha256=response_sha256,
            refinement_prompt_sha256=refinement_prompt_sha256,
            refinement_response_sha256=refinement_response_sha256,
            atoms=tuple(atoms),
            diagnostics=tuple(diagnostics),
        )

    def _refinement_prompt(
        self,
        atoms: list[EvidenceQueryAtom],
        repository_context: str,
    ) -> str:
        template = self.refine_prompt_path.read_text(encoding="utf-8")
        payload = {
            "initial_atoms": [atom.model_dump(mode="json") for atom in atoms],
            "atom_repository_context": repository_context,
        }
        return template.replace(
            "{{REFINEMENT_INPUT_JSON}}",
            json.dumps(payload, ensure_ascii=False, sort_keys=True),
        )

    def _prompt(self, submission: Submission, claim: Claim) -> str:
        template = self.prompt_path.read_text(encoding="utf-8")
        payload = {
            "submission_id": submission.id,
            "claim_type": claim.type.value,
            "claim_text": claim.text,
            "dependency_clue": claim.dependency,
            "pitch": submission.pitch,
            "readme": submission.readme[: self.max_readme_chars],
        }
        return template.replace(
            "{{QUERY_INPUT_JSON}}",
            json.dumps(payload, ensure_ascii=False, sort_keys=True),
        )


def _parse_atoms(rows: list[object]) -> tuple[list[EvidenceQueryAtom], list[str]]:
    atoms: list[EvidenceQueryAtom] = []
    diagnostics: list[str] = []
    seen_names: set[str] = set()
    for index, row in enumerate(rows[:_MAX_ATOMS]):
        try:
            item = _AtomPayload.model_validate(row)
        except ValidationError as exc:
            diagnostics.append(f"atom[{index}] schema rejected: {exc.errors()[0]['msg']}")
            continue
        name = _clean_value(item.name)
        if not name or name.casefold() in seen_names:
            continue
        aliases = _clean_aliases(item.aliases)
        if not aliases:
            diagnostics.append(f"atom[{index}] has no distinctive code-search aliases")
            continue
        seen_names.add(name.casefold())
        atoms.append(EvidenceQueryAtom(name=name, aliases=aliases))
    return atoms, diagnostics


def _parse_json_object(raw: str) -> tuple[dict[str, object] | None, str]:
    text = raw.strip()
    if text.startswith("```"):
        first_newline = text.find("\n")
        last_fence = text.rfind("```")
        if first_newline >= 0 and last_fence > first_newline:
            text = text[first_newline + 1 : last_fence].strip()
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        return None, "planner response did not contain a JSON object"
    try:
        parsed = json.loads(text[start : end + 1])
    except json.JSONDecodeError as exc:
        return None, f"planner response was invalid JSON: {exc.msg}"
    if not isinstance(parsed, dict):
        return None, "planner response JSON must be an object"
    return parsed, ""


def _clean_aliases(values: tuple[str, ...]) -> tuple[str, ...]:
    out: list[str] = []
    seen: set[str] = set()
    for raw in values[:_MAX_ALIASES]:
        value = _clean_value(raw)
        key = value.casefold()
        alphanumeric = re.sub(r"[^a-z0-9]", "", key)
        if (
            not value
            or key in _GENERIC_ALIASES
            or len(alphanumeric) < 3
            or key in seen
        ):
            continue
        seen.add(key)
        out.append(value)
    return tuple(out)


def _clean_value(raw: str) -> str:
    return " ".join(str(raw).strip().split())[:_MAX_VALUE_CHARS]
