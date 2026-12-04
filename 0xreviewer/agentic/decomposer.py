"""Candidate-constrained, RRD-style claim decomposition for Python reviews."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .models import (
    ClaimAlias,
    ClaimSemantic,
    FilteredClaimCandidate,
    PythonProjectIndex,
    SourceUnit,
    SourceUnitKind,
)
from .families import ClaimFamilyAtom, ClaimFamilyGroup, cluster_claim_atoms
from ..claims.models import ClaimDraft, ClaimSource, ClaimSourceSpan
from ..harness.backends import LLMBackend
from ..schema import ClaimType


_PROMPT_PATH = Path(__file__).with_name("prompts") / "claim_decompose.txt"


class _ClaimChoice(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_unit_id: str
    dependency_candidate_id: str | None = None
    claimed_behavior: str = Field(min_length=1, max_length=500)


class _FilteredChoice(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_unit_id: str
    dependency_candidate_id: str | None = None
    reason: str = Field(min_length=1, max_length=500)


class _Response(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claims: tuple[_ClaimChoice, ...] = Field(default=(), max_length=120)
    filtered: tuple[_FilteredChoice, ...] = Field(default=(), max_length=200)


class ConstrainedClaimResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    drafts: tuple[ClaimDraft, ...] = ()
    semantics: tuple[ClaimSemantic, ...] = ()
    deferred_semantics: tuple[ClaimSemantic, ...] = ()
    filtered: tuple[FilteredClaimCandidate, ...] = ()
    diagnostics: tuple[str, ...] = ()
    response_hash: str


class ConstrainedClaimDecomposer:
    """Let the LLM select stable IDs; all names and spans are index-owned."""

    def __init__(self, backend: LLMBackend, *, prompt_path: str | Path = _PROMPT_PATH) -> None:
        self.backend = backend
        self.prompt_path = Path(prompt_path)

    def decompose(self, index: PythonProjectIndex) -> ConstrainedClaimResult:
        prompt = self._prompt(index)
        response = self.backend.complete(prompt)
        response_hash = hashlib.sha256(response.encode("utf-8")).hexdigest()
        try:
            payload = _Response.model_validate(_json_object(response))
        except (ValueError, ValidationError, json.JSONDecodeError) as exc:
            return ConstrainedClaimResult(
                response_hash=response_hash,
                diagnostics=(f"claim decomposition response rejected: {exc}",),
            )

        units = {item.id: item for item in index.source_units}
        dependencies = {item.id: item for item in index.dependency_candidates}
        candidates: list[tuple[_ClaimChoice, SourceUnit]] = []
        filtered: list[FilteredClaimCandidate] = [
            FilteredClaimCandidate(
                source_unit_id=item.source_unit_id,
                dependency_candidate_id=item.dependency_candidate_id,
                reason=f"llm:{item.reason}",
            )
            for item in payload.filtered
            if item.source_unit_id in units
        ]
        filtered.extend(
            FilteredClaimCandidate(
                source_unit_id=unit.id,
                reason=_non_claim_reason(unit.kind),
            )
            for unit in index.source_units
            if unit.kind is not SourceUnitKind.ASSERTION
        )
        diagnostics: list[str] = []
        for choice in payload.claims:
            unit = units.get(choice.source_unit_id)
            if unit is None:
                diagnostics.append("claim choice referenced an unknown source unit ID")
                continue
            dependency = (
                dependencies.get(choice.dependency_candidate_id)
                if choice.dependency_candidate_id
                else None
            )
            if choice.dependency_candidate_id and dependency is None:
                diagnostics.append("claim choice referenced an unknown dependency candidate ID")
                continue
            if dependency is not None and dependency.id not in unit.dependency_candidate_ids:
                diagnostics.append(
                    f"{unit.id}: dependency candidate is not lexically available for source unit"
                )
                continue
            if unit.kind is not SourceUnitKind.ASSERTION:
                filtered.append(
                    FilteredClaimCandidate(
                        source_unit_id=unit.id,
                        dependency_candidate_id=dependency.id if dependency else None,
                        reason=_non_claim_reason(unit.kind),
                    )
                )
                continue
            candidates.append((choice, unit))

        accounted = {unit.id for _choice, unit in candidates}
        accounted.update(
            item.source_unit_id
            for item in payload.filtered
            if item.source_unit_id in units
            and units[item.source_unit_id].kind is SourceUnitKind.ASSERTION
            and "redundant" in item.reason.lower()
        )
        for unit in index.source_units:
            if unit.kind is SourceUnitKind.ASSERTION and unit.id not in accounted:
                candidates.append(
                    (
                        _ClaimChoice(
                            source_unit_id=unit.id,
                            claimed_behavior=unit.text,
                        ),
                        unit,
                    )
                )
                diagnostics.append(
                    f"{unit.id}: decomposer omitted current assertion; preserved as unrouted capability"
                )

        selected: list[tuple[_ClaimChoice, SourceUnit]] = []
        seen: set[tuple[str | None, str]] = set()
        for choice, unit in sorted(candidates, key=lambda item: _claim_priority(item[1])):
            key = (choice.dependency_candidate_id, _normalized_behavior(choice.claimed_behavior))
            if key in seen:
                filtered.append(
                    FilteredClaimCandidate(
                        source_unit_id=unit.id,
                        dependency_candidate_id=choice.dependency_candidate_id,
                        reason="redundant_atomic_claim",
                    )
                )
                continue
            seen.add(key)
            selected.append((choice, unit))
        if len(selected) > 120:
            diagnostics.append("claim universe truncated at 120 atomic current assertions")
            for choice, unit in selected[120:]:
                filtered.append(
                    FilteredClaimCandidate(
                        source_unit_id=unit.id,
                        dependency_candidate_id=choice.dependency_candidate_id,
                        reason="claim_universe_limit",
                    )
                )
            selected = selected[:120]

        atoms = [
            ClaimFamilyAtom(
                source_unit=unit,
                claimed_behavior=choice.claimed_behavior,
                dependency_candidate_id=choice.dependency_candidate_id,
            )
            for choice, unit in selected
        ]
        core_families, deferred_families = cluster_claim_atoms(atoms)
        diagnostics.append(
            f"claim_family_summary: atoms={len(atoms)}; core={len(core_families)}; "
            f"deferred={len(deferred_families)}"
        )

        drafts: list[ClaimDraft] = []
        semantics: list[ClaimSemantic] = []
        deferred_semantics: list[ClaimSemantic] = []
        for family, is_core in (
            *((item, True) for item in core_families),
            *((item, False) for item in deferred_families),
        ):
            atom = family.canonical
            unit = atom.source_unit
            dependency = (
                dependencies[atom.dependency_candidate_id]
                if atom.dependency_candidate_id
                else None
            )
            draft_id = _draft_id(unit, atom.dependency_candidate_id, atom.claimed_behavior)
            span = ClaimSourceSpan(
                source=ClaimSource(unit.source),
                start=unit.start,
                end=unit.end,
                text=unit.text,
            )
            drafts.append(
                ClaimDraft(
                    id=draft_id,
                    claim_type=ClaimType.SDK if dependency else ClaimType.CAPABILITY,
                    dependency_candidates=(dependency.import_name,) if dependency else (),
                    source_span=span,
                    extractor_id=self.backend.id,
                )
            )
            semantic = _claim_semantic(family, draft_id, is_core=is_core)
            semantics.append(semantic)
            if not is_core:
                deferred_semantics.append(semantic)
        return ConstrainedClaimResult(
            drafts=tuple(drafts),
            semantics=tuple(semantics),
            deferred_semantics=tuple(deferred_semantics),
            filtered=tuple(_dedupe_filtered(filtered)),
            diagnostics=tuple(diagnostics),
            response_hash=response_hash,
        )

    def _prompt(self, index: PythonProjectIndex) -> str:
        template = self.prompt_path.read_text(encoding="utf-8")
        payload = {
            "source_units": [
                item.model_dump(mode="json")
                for item in index.source_units
                if item.kind is SourceUnitKind.ASSERTION
            ],
            "dependency_candidates": [
                item.model_dump(mode="json") for item in index.dependency_candidates
            ],
        }
        return template.replace("{{INPUT_JSON}}", json.dumps(payload, ensure_ascii=False))


def _claim_priority(unit: SourceUnit) -> tuple[int, int, int, int, str]:
    kind = 0 if unit.kind is SourceUnitKind.ASSERTION else 1
    lowered = unit.text.lower()
    role = 0 if any(marker in lowered for marker in ("powered by", " for ", "uses ")) else 1
    return (kind, role, len(unit.dependency_candidate_ids), len(unit.text), unit.id)


def _draft_id(unit: SourceUnit, dependency_id: str | None, behavior: str) -> str:
    digest = hashlib.sha256(
        f"{unit.id}|{dependency_id or 'capability'}|{_normalized_behavior(behavior)}".encode(
            "utf-8"
        )
    ).hexdigest()[:16]
    return f"claim:{digest}"


def _normalized_behavior(value: str) -> str:
    return " ".join(value.lower().split())


def _claim_semantic(
    family: ClaimFamilyGroup,
    claim_id: str,
    *,
    is_core: bool,
) -> ClaimSemantic:
    atom = family.canonical
    return ClaimSemantic(
        claim_id=claim_id,
        family_id=family.family_id,
        family_key=family.family_key,
        review_tier=family.review_tier,
        is_core=is_core,
        source_unit_id=atom.source_unit.id,
        claimed_behavior=atom.claimed_behavior,
        dependency_candidate_id=atom.dependency_candidate_id,
        aliases=tuple(_claim_alias(item) for item in family.aliases),
    )


def _claim_alias(atom: ClaimFamilyAtom) -> ClaimAlias:
    unit = atom.source_unit
    return ClaimAlias(
        source_unit_id=unit.id,
        source=unit.source,
        start=unit.start,
        end=unit.end,
        text=unit.text,
        claimed_behavior=atom.claimed_behavior,
        dependency_candidate_id=atom.dependency_candidate_id,
    )


def _non_claim_reason(kind: SourceUnitKind) -> str:
    if kind in {SourceUnitKind.SETUP, SourceUnitKind.DEMO}:
        return "setup_or_demo_not_capability"
    if kind is SourceUnitKind.FUTURE:
        return "future_not_current_claim"
    if kind is SourceUnitKind.CONTEXT:
        return "context_not_capability"
    return "component_container_not_atomic"


def _dedupe_filtered(items: list[FilteredClaimCandidate]) -> list[FilteredClaimCandidate]:
    out: list[FilteredClaimCandidate] = []
    seen: set[tuple[str, str | None, str]] = set()
    for item in items:
        key = (item.source_unit_id, item.dependency_candidate_id, item.reason)
        if key not in seen:
            seen.add(key)
            out.append(item)
    return out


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
        raise ValueError("response did not contain a JSON object")
    parsed = json.loads(text[start : end + 1])
    if not isinstance(parsed, dict):
        raise ValueError("response JSON must be an object")
    return parsed
