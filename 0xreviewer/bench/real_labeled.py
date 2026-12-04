"""Loader for hand-labeled real hackathon project markdown tables."""

from __future__ import annotations

import re
import warnings
from collections import Counter
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from ..rubric import CEMType, ClaimLabel, DisclosureStatus
from ..schema import Claim, ClaimType, Evidence, EvidenceKind, Submission, Verdict


class RealLabeledRecord(BaseModel):
    """One row from a real-project markdown label table."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    source: str
    project: str
    event: str
    award_status: str
    project_url: str
    repo_url: str
    dependency_clues: str
    raw_cem: str
    evidence_text: str = ""
    claim: Claim
    label: ClaimLabel
    verdict_provenance: Literal["human_table"] = "human_table"
    disclosure_provenance: Literal[
        "human_table", "inferred_from_evidence", "not_provided"
    ] = "not_provided"
    cem_type_provenance: Literal[
        "human_table", "inferred_from_evidence", "not_provided"
    ] = "not_provided"

    def to_submission(self) -> Submission:
        return Submission(
            id=self.id,
            pitch=self.dependency_clues,
            readme=self.evidence_text,
            claims=(self.claim,),
            meta={
                "source": self.source,
                "project": self.project,
                "event": self.event,
                "award_status": self.award_status,
                "project_url": self.project_url,
                "repo_url": self.repo_url,
                "label_source": "real_labeled_markdown",
                "verdict_provenance": self.verdict_provenance,
                "disclosure_provenance": self.disclosure_provenance,
                "cem_type_provenance": self.cem_type_provenance,
            },
        )


class RealLabeledSummary(BaseModel):
    """Stable counts for paper tables and sanity checks."""

    model_config = ConfigDict(extra="forbid")

    total: int
    verdict_counts: dict[str, int] = Field(default_factory=dict)
    disclosure_counts: dict[str, int] = Field(default_factory=dict)
    source_counts: dict[str, int] = Field(default_factory=dict)


_HEADER = (
    "新编号",
    "来源",
    "项目",
    "事件",
    "排名/获奖状态",
    "项目链接",
    "GitHub repo",
    "声称组件/依赖线索",
    "是否存在cem",
    "证据",
)
_CEM_TRUE = {"是", "存在cem", "ghost"}
_CEM_FALSE = {"否", "不存在cem", "real"}
_CEM_PART = {"部分", "ambiguous", "部分/ambiguous", "partial"}
_CEM_INC = {"不确定", "无法判断", "inc", "inconclusive"}
_HONEST_PATTERNS = (
    "not yet",
    "coming soon",
    "got stuck",
    "stuck due to",
    "to be implemented",
    "unchecked",
    "未完成",
    "待核验",
    "不完整",
    "还未",
    "尚未",
    "未来",
)


def load_real_labeled_markdown(path: str | Path) -> list[RealLabeledRecord]:
    """Parse the first project markdown table into schema-compatible records."""
    return parse_real_labeled_markdown(Path(path).read_text(encoding="utf-8"))


def parse_real_labeled_markdown(text: str) -> list[RealLabeledRecord]:
    """Parse a real-project markdown label table.

    The original file remains the human-facing source of truth. This loader only normalizes
    its rows into the repository's existing ``Submission`` and ``ClaimLabel`` types.
    """
    rows: list[RealLabeledRecord] = []
    header: list[str] | None = None
    in_table = False
    for line in text.splitlines():
        if not line.startswith("|"):
            if in_table:
                break
            continue
        cells = _split_markdown_row(line)
        if cells[: len(_HEADER)] == list(_HEADER):
            header = cells
            in_table = True
            continue
        if not in_table or _is_separator(cells):
            continue
        if header is None:
            raise ValueError("project label table header was not found")
        if len(cells) != len(header):
            warnings.warn(
                f"skipping row with {len(cells)} columns; expected {len(header)}: {line}",
                stacklevel=2,
            )
            continue
        if not cells[0].isdigit():
            warnings.warn(f"skipping row with non-numeric id: {line}", stacklevel=2)
            continue
        rows.append(_record(dict(zip(header, cells, strict=True))))
    if not in_table:
        raise ValueError("project label table header was not found")
    if not rows:
        raise ValueError("project label table contained no valid rows")
    return rows


def summarize_real_labeled(records: list[RealLabeledRecord]) -> RealLabeledSummary:
    """Summarize normalized labels."""
    return RealLabeledSummary(
        total=len(records),
        verdict_counts=dict(sorted(Counter(r.label.verdict.value for r in records).items())),
        disclosure_counts=dict(
            sorted(
                Counter(
                    r.label.disclosure.value for r in records if r.label.verdict is Verdict.CEM
                ).items()
            )
        ),
        source_counts=dict(sorted(Counter(r.source for r in records).items())),
    )


def _record(row: dict[str, str]) -> RealLabeledRecord:
    raw_id = row["新编号"]
    source = row["来源"]
    project = row["项目"]
    event = row["事件"]
    award_status = row["排名/获奖状态"]
    project_url = row["项目链接"]
    repo_url = row["GitHub repo"]
    dependency_clues = row["声称组件/依赖线索"]
    raw_cem = _optional(row, "human_verdict", "人工CEM判断") or row["是否存在cem"]
    evidence_text = row["证据"]
    submission_id = f"real-labeled-{int(raw_id):03d}"
    claim = Claim(
        id=f"{submission_id}-c0",
        type=_claim_type(dependency_clues),
        dependency=dependency_clues or "claimed dependency",
        text=dependency_clues or project,
    )
    verdict = _verdict(raw_cem)
    disclosure, disclosure_provenance = _labeled_disclosure(verdict, row, evidence_text)
    cem_type, cem_type_provenance = _labeled_cem_type(verdict, row, evidence_text)
    label = ClaimLabel(
        submission_id=submission_id,
        claim_id=claim.id,
        verdict=verdict,
        disclosure=disclosure,
        cem_type=cem_type,
        evidence=(
            Evidence(kind=EvidenceKind.TEXT, pointer="real_labeled_markdown", detail=evidence_text),
        )
        if evidence_text
        else (),
        annotator_id=_optional(row, "annotator_id", "标注员") or None,
        notes=_optional(row, "annotation_notes", "标注备注") or None,
    )
    return RealLabeledRecord(
        id=submission_id,
        source=source,
        project=project,
        event=event,
        award_status=award_status,
        project_url=project_url,
        repo_url=repo_url,
        dependency_clues=dependency_clues,
        raw_cem=raw_cem,
        evidence_text=evidence_text,
        claim=claim,
        label=label,
        disclosure_provenance=disclosure_provenance,
        cem_type_provenance=cem_type_provenance,
    )


def _split_markdown_row(line: str) -> list[str]:
    cells: list[str] = []
    current: list[str] = []
    escaped = False
    body = line.strip()
    if body.startswith("|"):
        body = body[1:]
    if body.endswith("|"):
        body = body[:-1]
    for char in body:
        if escaped:
            current.append(char)
            escaped = False
        elif char == "\\":
            current.append(char)
            escaped = True
        elif char == "|":
            cells.append(_clean_cell("".join(current)))
            current = []
        else:
            current.append(char)
    cells.append(_clean_cell("".join(current)))
    return cells


def _clean_cell(value: str) -> str:
    return re.sub(r"\s+", " ", value.replace("\\|", "|")).strip()


def _is_separator(cells: list[str]) -> bool:
    return all(set(cell.replace(":", "").strip()) <= {"-"} for cell in cells)


def _verdict(raw: str) -> Verdict:
    normalized = raw.strip().lower()
    if normalized in _CEM_TRUE:
        return Verdict.CEM
    if normalized in _CEM_FALSE:
        return Verdict.SUP
    if normalized in _CEM_PART:
        return Verdict.PART
    if normalized in _CEM_INC:
        return Verdict.INC
    raise ValueError(f"unknown CEM label: {raw!r}")


def _labeled_disclosure(
    verdict: Verdict,
    row: dict[str, str],
    evidence_text: str,
) -> tuple[DisclosureStatus, Literal["human_table", "inferred_from_evidence", "not_provided"]]:
    explicit = _optional(row, "human_disclosure", "disclosure", "人工披露")
    if explicit:
        return _explicit_disclosure(verdict, explicit), "human_table"
    inferred = _disclosure(verdict, evidence_text)
    if verdict is Verdict.CEM and inferred is DisclosureStatus.HONEST_INCOMPLETE:
        return inferred, "inferred_from_evidence"
    return inferred, "not_provided"


def _disclosure(verdict: Verdict, evidence_text: str) -> DisclosureStatus:
    # Never auto-assign DECEPTIVE from a keyword heuristic: false-accusing an honest team is the
    # worst failure this system can make. A human must mark deception explicitly. We only infer
    # HONEST_INCOMPLETE (the safe, non-accusatory direction) from disclosure language; every other
    # CEM stays UNCLEAR and is routed to human adjudication by the aggregator.
    if verdict is not Verdict.CEM:
        return DisclosureStatus.UNCLEAR
    lowered = evidence_text.lower()
    if any(pattern in lowered for pattern in _HONEST_PATTERNS):
        return DisclosureStatus.HONEST_INCOMPLETE
    return DisclosureStatus.UNCLEAR


def _labeled_cem_type(
    verdict: Verdict,
    row: dict[str, str],
    evidence_text: str,
) -> tuple[CEMType, Literal["human_table", "inferred_from_evidence", "not_provided"]]:
    explicit = _optional(row, "cem_type", "CEM类型", "CEM 类型")
    if explicit:
        return _explicit_cem_type(verdict, explicit), "human_table"
    inferred = _cem_type(verdict, evidence_text)
    if verdict is Verdict.CEM and inferred is not CEMType.UNKNOWN:
        return inferred, "inferred_from_evidence"
    return inferred, "not_provided"


def _cem_type(verdict: Verdict, evidence_text: str) -> CEMType:
    if verdict is not Verdict.CEM:
        return CEMType.NONE
    lowered = evidence_text.lower()
    if "dead import" in lowered or "unused" in lowered or "没有使用" in evidence_text:
        return CEMType.DEAD_IMPORT
    if "mock" in lowered or "stub" in lowered or "模拟" in evidence_text:
        return CEMType.STUB
    if "hardcoded" in lowered or "硬编码" in evidence_text:
        return CEMType.HARDCODED_OUTPUT
    if "主路径" in evidence_text or "main path" in lowered or "off path" in lowered:
        return CEMType.OFF_PATH
    if "package 无" in evidence_text or "not found" in lowered or "absent" in lowered:
        return CEMType.ABSENT
    return CEMType.UNKNOWN


def _optional(row: dict[str, str], *names: str) -> str:
    for name in names:
        value = row.get(name, "").strip()
        if value:
            return value
    return ""


def _explicit_disclosure(verdict: Verdict, raw: str) -> DisclosureStatus:
    normalized = raw.strip().lower().replace("-", "_")
    if normalized in {"", "none", "n/a", "na", "not_applicable"}:
        return DisclosureStatus.UNCLEAR
    mapping = {
        "deceptive": DisclosureStatus.DECEPTIVE,
        "honest": DisclosureStatus.HONEST_INCOMPLETE,
        "honest_incomplete": DisclosureStatus.HONEST_INCOMPLETE,
        "unclear": DisclosureStatus.UNCLEAR,
        "withheld": DisclosureStatus.WITHHELD,
    }
    if normalized not in mapping:
        raise ValueError(f"unknown disclosure label: {raw!r}")
    disclosure = mapping[normalized]
    if verdict is not Verdict.CEM and disclosure is not DisclosureStatus.UNCLEAR:
        raise ValueError("non-CEM rows cannot carry deceptive/honest disclosure labels")
    return disclosure


def _explicit_cem_type(verdict: Verdict, raw: str) -> CEMType:
    normalized = raw.strip().lower().replace("-", "_")
    if normalized in {"", "none", "n/a", "na", "not_applicable"}:
        return CEMType.NONE
    try:
        cem_type = CEMType(normalized)
    except ValueError as exc:
        raise ValueError(f"unknown CEM type: {raw!r}") from exc
    if verdict is not Verdict.CEM and cem_type is not CEMType.NONE:
        raise ValueError("non-CEM rows cannot carry a concrete CEM type")
    return cem_type


_ML_TOKENS = ("model", "gemini", "openai", "claude", "llm", "gpt", "langchain", "ml", "ai")
_ONCHAIN_TOKENS = ("contract", "on-chain", "onchain", "web3", "evm", "solidity", "blockchain")


def _claim_type(dependency_clues: str) -> ClaimType:
    # Word-boundary match, and check ML before on-chain, so "LangChain" is not mistaken for a
    # smart contract (bare substring "chain" matched "langchain" before). Still a heuristic.
    lowered = dependency_clues.lower()

    def has(token: str) -> bool:
        return re.search(rf"\b{re.escape(token)}\b", lowered) is not None

    if any(has(token) for token in _ML_TOKENS):
        return ClaimType.ML_MODEL
    if any(has(token) for token in _ONCHAIN_TOKENS):
        return ClaimType.ONCHAIN_CONTRACT
    return ClaimType.SDK
