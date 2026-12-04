"""LLM-backed ClaimDraft extraction with deterministic source-span verification."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .models import (
    ClaimDraft,
    ClaimExtraction,
    ClaimSource,
    ClaimSourceSpan,
)
from ..harness.backends import LLMBackend
from ..schema import ClaimType, Submission


_PROMPT_PATH = Path(__file__).with_name("prompts") / "claim_draft.txt"
_MAX_CANDIDATES = 12
_MAX_CANDIDATE_CHARS = 240


class _DraftPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source: ClaimSource
    quote: str = Field(min_length=1)
    start: int | None = Field(default=None, ge=0)
    end: int | None = Field(default=None, ge=0)
    claim_type: ClaimType
    dependency_candidates: tuple[str, ...] = ()
    demo_entry_candidates: tuple[str, ...] = ()
    chain_candidates: tuple[str, ...] = ()
    address_candidates: tuple[str, ...] = ()
    tx_hash_candidates: tuple[str, ...] = ()


class ClaimDraftExtractor:
    """Use an LLM only to propose typed search candidates, never to accept a claim."""

    def __init__(
        self,
        backend: LLMBackend,
        *,
        prompt_path: str | Path = _PROMPT_PATH,
        max_source_chars: int = 24000,
    ) -> None:
        self.backend = backend
        self.prompt_path = Path(prompt_path)
        self.max_source_chars = max_source_chars

    def extract(self, submission: Submission) -> ClaimExtraction:
        source_texts = {
            ClaimSource.PITCH: submission.pitch[: self.max_source_chars],
            ClaimSource.README: submission.readme[: self.max_source_chars],
        }
        prompt = self._prompt(submission, source_texts)
        response = self.backend.complete(prompt)
        response_hash = hashlib.sha256(response.encode("utf-8")).hexdigest()
        parsed, parse_diagnostic = _parse_response(response)
        if parsed is None:
            return ClaimExtraction(
                extractor_id=self.backend.id,
                response_hash=response_hash,
                diagnostics=(parse_diagnostic,),
            )

        raw_items = parsed.get("claims")
        if not isinstance(raw_items, list):
            return ClaimExtraction(
                extractor_id=self.backend.id,
                response_hash=response_hash,
                diagnostics=("response field 'claims' must be a list",),
            )

        drafts: list[ClaimDraft] = []
        seen_draft_ids: set[str] = set()
        diagnostics: list[str] = []
        dropped = 0
        for index, raw_item in enumerate(raw_items):
            try:
                payload = _DraftPayload.model_validate(raw_item)
            except ValidationError as exc:
                dropped += 1
                diagnostics.append(f"claim[{index}] schema rejected: {_validation_summary(exc)}")
                continue

            source_text = source_texts[payload.source]
            span = _verified_span(payload, source_text)
            if span is None:
                dropped += 1
                diagnostics.append(
                    f"claim[{index}] quote is absent, ambiguous, or inconsistent with offsets"
                )
                continue

            dependency_candidates = _clean_candidates(payload.dependency_candidates)
            demo_entry_candidates = _clean_candidates(payload.demo_entry_candidates)
            chain_candidates = _clean_candidates(payload.chain_candidates)
            address_candidates = _clean_candidates(payload.address_candidates)
            tx_hash_candidates = _clean_candidates(payload.tx_hash_candidates)
            draft_id = _draft_id(
                submission.id,
                span,
                payload.claim_type,
                dependency_candidates,
                demo_entry_candidates,
                chain_candidates,
                address_candidates,
                tx_hash_candidates,
            )
            if draft_id in seen_draft_ids:
                dropped += 1
                diagnostics.append(f"claim[{index}] duplicated an earlier draft")
                continue
            seen_draft_ids.add(draft_id)
            drafts.append(
                ClaimDraft(
                    id=draft_id,
                    claim_type=payload.claim_type,
                    dependency_candidates=dependency_candidates,
                    demo_entry_candidates=demo_entry_candidates,
                    chain_candidates=chain_candidates,
                    address_candidates=address_candidates,
                    tx_hash_candidates=tx_hash_candidates,
                    source_span=span,
                    extractor_id=self.backend.id,
                )
            )

        return ClaimExtraction(
            drafts=tuple(drafts),
            extractor_id=self.backend.id,
            response_hash=response_hash,
            dropped_items=dropped,
            diagnostics=tuple(diagnostics),
        )

    def _prompt(
        self,
        submission: Submission,
        source_texts: dict[ClaimSource, str],
    ) -> str:
        template = self.prompt_path.read_text(encoding="utf-8")
        payload = {
            "submission_id": submission.id,
            "pitch": source_texts[ClaimSource.PITCH],
            "readme": source_texts[ClaimSource.README],
        }
        return template.replace("{{SUBMISSION_JSON}}", json.dumps(payload, ensure_ascii=False))


def _parse_response(response: str) -> tuple[dict[str, Any] | None, str]:
    text = response.strip()
    if text.startswith("```"):
        first_newline = text.find("\n")
        last_fence = text.rfind("```")
        if first_newline >= 0 and last_fence > first_newline:
            text = text[first_newline + 1 : last_fence].strip()
    if not text.startswith("{") or not text.endswith("}"):
        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end <= start:
            return None, "extractor response did not contain a JSON object"
        text = text[start : end + 1]
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        return None, f"extractor response was invalid JSON: {exc.msg}"
    if not isinstance(parsed, dict):
        return None, "extractor response JSON must be an object"
    return parsed, ""


def _verified_span(payload: _DraftPayload, source_text: str) -> ClaimSourceSpan | None:
    quote = payload.quote
    if payload.start is not None and payload.end is not None:
        if payload.end > payload.start and source_text[payload.start : payload.end] == quote:
            return ClaimSourceSpan(
                source=payload.source,
                start=payload.start,
                end=payload.end,
                text=quote,
            )

    starts: list[int] = []
    cursor = 0
    while True:
        found = source_text.find(quote, cursor)
        if found < 0:
            break
        starts.append(found)
        cursor = found + 1
        if len(starts) > 1:
            break
    if len(starts) != 1:
        return None
    start = starts[0]
    return ClaimSourceSpan(
        source=payload.source,
        start=start,
        end=start + len(quote),
        text=quote,
    )


def _clean_candidates(values: tuple[str, ...]) -> tuple[str, ...]:
    out: list[str] = []
    seen: set[str] = set()
    for raw in values[:_MAX_CANDIDATES]:
        value = " ".join(raw.strip().split())[:_MAX_CANDIDATE_CHARS]
        key = value.lower()
        if not value or key in seen:
            continue
        seen.add(key)
        out.append(value)
    return tuple(out)


def _draft_id(
    submission_id: str,
    span: ClaimSourceSpan,
    claim_type: ClaimType,
    *candidate_groups: tuple[str, ...],
) -> str:
    candidates = json.dumps(candidate_groups, ensure_ascii=False, separators=(",", ":"))
    material = (
        f"{submission_id}|{span.source.value}|{span.start}|{span.end}|{span.text}|"
        f"{claim_type.value}|{candidates}"
    )
    digest = hashlib.sha256(material.encode("utf-8")).hexdigest()[:16]
    return f"{submission_id}:draft:{digest}"


def _validation_summary(exc: ValidationError) -> str:
    messages = []
    for error in exc.errors()[:3]:
        location = ".".join(str(part) for part in error.get("loc", ())) or "item"
        messages.append(f"{location}: {error.get('msg', 'invalid')}")
    return "; ".join(messages)
