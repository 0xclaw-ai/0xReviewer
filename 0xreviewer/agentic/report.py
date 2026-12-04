"""Streaming events and compact JSON/Markdown output for agentic review."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import re

from .models import AgenticClaimReview, AgenticProjectReview


class EventLog:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.path.open("w", encoding="utf-8")

    def emit(
        self,
        stage: str,
        status: str,
        duration_s: float,
        detail: str | None,
    ) -> None:
        payload = {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "detail": redact_sensitive_text((detail or "")[-1000:]) or None,
            "duration_s": round(duration_s, 3),
            "stage": stage,
            "status": status,
        }
        self._file.write(json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n")
        self._file.flush()

    def close(self) -> None:
        self._file.close()

    def __enter__(self) -> EventLog:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()


_SECRET_PATTERNS = (
    re.compile(r"AIza[0-9A-Za-z_-]{20,}"),
    re.compile(r"\bsk-[0-9A-Za-z_-]{16,}"),
    re.compile(r"\b(?:ghp|github_pat)_[0-9A-Za-z_]{20,}"),
)


def redact_sensitive_text(value: str) -> str:
    """Remove common credential shapes from untrusted terminal/model artifacts."""

    redacted = value
    for pattern in _SECRET_PATTERNS:
        redacted = pattern.sub("<redacted-secret>", redacted)
    return redacted


def redact_artifact_tree(root: str | Path) -> int:
    """Mechanically scrub already-written text artifacts under one explicit run root."""

    base = Path(root)
    changed = 0
    for path in sorted(base.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in {
            ".json",
            ".jsonl",
            ".md",
            ".patch",
            ".txt",
        }:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        redacted = redact_sensitive_text(text)
        if redacted != text:
            path.write_text(redacted, encoding="utf-8")
            changed += 1
    return changed


def write_review(review: AgenticProjectReview, out_dir: str | Path) -> None:
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    (root / "review.json").write_text(
        redact_sensitive_text(review.model_dump_json(indent=2)),
        encoding="utf-8",
    )
    (root / "report.md").write_text(
        redact_sensitive_text(_markdown(review)),
        encoding="utf-8",
    )


def _markdown(review: AgenticProjectReview) -> str:
    core_claims = tuple(item for item in review.claims if item.is_core)
    deferred_claims = tuple(item for item in review.claims if not item.is_core)
    verdicts = Counter(item.verdict.value for item in review.claims)
    accounted_atoms = sum(1 + len(item.aliases) for item in review.claims)
    lines = [
        f"# Agentic review: {review.submission_id}",
        "",
        "## Executive Summary",
        "",
        f"- Status: `{review.status.value}`",
        f"- Duration: `{review.duration_s:.2f}s / {review.budget_s}s`",
        f"- Model: `{review.model_id}`",
        f"- Claim atoms accounted for: `{accounted_atoms}`",
        f"- Core / deferred families: `{len(core_claims)} / {len(deferred_claims)}`",
        "- Verdicts: `"
        + ", ".join(f"{key}={value}" for key, value in sorted(verdicts.items()))
        + "`",
        f"- Plan: `{review.plan_hash or 'none'}`",
        f"- Entry: `{review.selected_entry.rel_path if review.selected_entry else 'none'}`",
        f"- Action: `{review.selected_action.type.value if review.selected_action else 'none'}`",
        "- Setup packages: `"
        + ", ".join(review.execution.setup_packages if review.execution else ())
        + "`",
        f"- Readiness: `{review.execution.readiness_status if review.execution else 'not_run'}`",
        f"- Startup: `{review.execution.startup_status if review.execution else 'not_run'}`",
        f"- Action executed: `{review.execution.action_status if review.execution else 'not_run'}`",
        "",
    ]
    lines.extend(
        (
            "## Core Claim Families",
            "",
            "| Tier | Family | Canonical behavior | Aliases | Dependency | Route | Verdict | Rationale |",
            "| --- | --- | --- | ---: | --- | --- | --- | --- |",
        )
    )
    for claim in core_claims:
        lines.append(_claim_row(claim))
    lines.append("")

    executed = tuple(item for item in review.claims if item.atoms)
    if executed:
        lines.extend(
            (
                "## Python Dynamic Evidence",
                "",
            )
        )
        for claim in executed:
            lines.extend(
                (
                    f"### Evidence Atoms: {claim.claimed_behavior or claim.claim.text} — `{claim.verdict.value}`",
                    "",
                    f"Dependency: `{claim.claim.dependency}` · Family: `{claim.family_key or ''}`",
                    "",
                    "| Fact | Probe | Outcome | Verdict | Evidence | Reason |",
                    "| --- | --- | --- | --- | --- | --- |",
                )
            )
            for atom in claim.atoms:
                lines.append(
                    "| "
                    + " | ".join(
                        (
                            _cell(atom.predicate),
                            atom.probe_template,
                            atom.outcome.value,
                            atom.verdict.value,
                            _cell(", ".join(item.pointer for item in atom.evidence)),
                            _cell(atom.reason),
                        )
                    )
                    + " |"
                )
            lines.append("")

    if deferred_claims:
        lines.extend(
            (
                "## Deferred Claim Families",
                "",
                "These families are routed and retained, but omitted from the reviewer-facing core set.",
                "",
                "| Tier | Family | Canonical behavior | Aliases | Route | Verdict | Rationale |",
                "| --- | --- | --- | ---: | --- | --- | --- |",
            )
        )
        for claim in deferred_claims:
            lines.append(
                f"| {claim.review_tier.value} | {_cell(claim.family_key or '')} | "
                f"{_cell(claim.claimed_behavior or claim.claim.text)} | {len(claim.aliases)} | "
                f"{claim.verification_route.value} | {claim.verdict.value} | "
                f"{_cell(claim.rationale)} |"
            )
        lines.append("")

    if review.execution is not None:
        lines.extend(
            (
                "## Execution stages",
                "",
                "| Stage | Status | Duration | Detail |",
                "| --- | --- | ---: | --- |",
            )
        )
        for step in review.execution.steps:
            lines.append(
                f"| {step.stage} | {step.status} | {step.duration_s:.2f}s | "
                f"{_cell(step.detail or step.stderr or '')} |"
            )
        lines.append("")

    aliased = tuple(item for item in review.claims if item.aliases)
    if aliased:
        lines.extend(("## Appendix: Claim Aliases", ""))
    for claim in aliased:
        lines.extend(
            (
                f"### `{claim.family_key or claim.claim.id}`",
                "",
                f"Canonical: {_cell(claim.claimed_behavior or claim.claim.text)}",
                "",
                "| Source span | Extracted behavior | Original text |",
                "| --- | --- | --- |",
            )
        )
        if claim.aliases:
            for alias in claim.aliases:
                lines.append(
                    f"| {alias.source}:{alias.start}-{alias.end} | "
                    f"{_cell(alias.claimed_behavior)} | {_cell(alias.text)} |"
                )
        lines.append("")

    if review.source_units:
        lines.extend(
            (
                "## Appendix: Source Units",
                "",
                "| Source unit | Kind | Candidate IDs | Text |",
                "| --- | --- | --- | --- |",
            )
        )
        for unit in review.source_units:
            lines.append(
                f"| {unit.id} | {unit.kind.value} | "
                f"{_cell(', '.join(unit.dependency_candidate_ids))} | {_cell(unit.text)} |"
            )
        lines.append("")
    if review.filtered_claims:
        lines.extend(
            (
                "## Appendix: Filtered Source Units",
                "",
                "| Source | Dependency | Reason |",
                "| --- | --- | --- |",
            )
        )
        for item in review.filtered_claims:
            lines.append(
                f"| {item.source_unit_id} | {item.dependency_candidate_id or ''} | "
                f"{_cell(item.reason)} |"
            )
        lines.append("")

    if review.diagnostics or review.extraction_diagnostics or review.skipped_claims:
        lines.extend(("## Appendix: Diagnostics", ""))
        lines.extend(
            f"- {_cell(item)}"
            for item in (
                *review.diagnostics,
                *review.extraction_diagnostics,
                *review.skipped_claims,
            )
        )
    lines.append("")
    return "\n".join(lines)


def _claim_row(claim: AgenticClaimReview) -> str:
    return (
        "| "
        + " | ".join(
            (
                claim.review_tier.value,
                _cell(claim.family_key or ""),
                _cell(claim.claimed_behavior or claim.claim.text),
                str(len(claim.aliases)),
                _cell(claim.claim.dependency),
                claim.verification_route.value,
                claim.verdict.value,
                _cell(claim.rationale),
            )
        )
        + " |"
    )


def _cell(value: str) -> str:
    return " ".join(value.replace("|", "\\|").split())
