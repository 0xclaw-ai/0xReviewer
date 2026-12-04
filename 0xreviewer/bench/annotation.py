"""Blind annotation templates, validation, and agreement reports for the real dataset."""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from .real_labeled import (
    _HEADER,
    _explicit_cem_type,
    _explicit_disclosure,
    _is_separator,
    _split_markdown_row,
    _verdict,
    parse_real_labeled_markdown,
)
from ..rubric import (
    CEMType,
    ClaimLabel,
    IAAResult,
    cohen_kappa,
    fleiss_kappa,
    percent_agreement,
)
from ..schema import Verdict


ANNOTATION_COLUMNS = (
    "human_verdict",
    "human_disclosure",
    "cem_type",
    "annotator_id",
    "annotation_notes",
)


class AnnotationIssue(BaseModel):
    """One actionable problem in a completed annotation table."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    row_id: str | None
    field: str
    message: str


class AnnotationValidation(BaseModel):
    """Validation result for one annotator's table."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    total_rows: int
    annotator_id: str | None
    complete: bool
    issues: tuple[AnnotationIssue, ...] = ()


class AnnotationIAAReport(BaseModel):
    """Agreement metrics with CEM-only fields evaluated on consensus-CEM items."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    annotators: tuple[str, ...]
    all_items: int
    consensus_cem_items: int
    metrics: tuple[IAAResult, ...]
    verdict_prevalence_by_annotator: dict[str, dict[str, int]] = Field(default_factory=dict)
    verdict_confusion_matrix: dict[str, dict[str, int]] = Field(default_factory=dict)
    per_class_positive_agreement: dict[str, float | None] = Field(default_factory=dict)
    disagreement_claim_ids: tuple[str, ...] = ()


def render_blind_template(
    source_text: str,
    *,
    annotator_id: str,
    included_row_ids: set[str] | None = None,
) -> str:
    """Render a blind table that hides source verdict/evidence and adds human columns."""
    if not annotator_id.strip():
        raise ValueError("annotator_id must not be empty")
    header, rows = _project_rows(source_text)
    output_header = [*header, *(column for column in ANNOTATION_COLUMNS if column not in header)]
    lines = [
        "# CEM 独立人工标注表",
        "",
        "> 请独立判断 `human_verdict`；原始 `是否存在cem` 已隐藏。",
        "> `human_verdict` 填 `是`、`否`、`部分` 或 `不确定`。仅在填 `是` 时，必须填写",
        "> `human_disclosure`（`deceptive` / `honest_incomplete` / `unclear`）和",
        "> `cem_type`（`absent` / `dead_import` / `off_path` / `stub` /",
        "> `hardcoded_output` / `build_time_only` / `no_op`）。`annotation_notes` 可选。",
        "> 证据不足时应填 `不确定`，不要强行判断，也不要参考系统输出。",
        "",
        _render_row(output_header),
        _render_row(["---"] * len(output_header)),
    ]
    for source in rows:
        if included_row_ids is not None and source.get(header[0], "") not in included_row_ids:
            continue
        rendered = dict(source)
        # The old rationale/evidence can reveal the old verdict just as directly as its label.
        rendered[header[-2]] = ""
        rendered[header[-1]] = ""
        rendered["是否存在cem"] = ""
        rendered.update(
            {
                "human_verdict": "",
                "human_disclosure": "",
                "cem_type": "",
                "annotator_id": annotator_id.strip(),
                "annotation_notes": "",
            }
        )
        lines.append(_render_row([rendered.get(column, "") for column in output_header]))
    return "\n".join(lines) + "\n"


def validate_annotation_markdown(text: str) -> AnnotationValidation:
    """Check that one blind annotation table is complete and internally consistent."""
    issues: list[AnnotationIssue] = []
    try:
        header, rows = _project_rows(text)
    except ValueError as exc:
        return AnnotationValidation(
            total_rows=0,
            annotator_id=None,
            complete=False,
            issues=(AnnotationIssue(row_id=None, field="table", message=str(exc)),),
        )
    missing_columns = [column for column in ANNOTATION_COLUMNS if column not in header]
    for column in missing_columns:
        issues.append(
            AnnotationIssue(row_id=None, field=column, message="required annotation column missing")
        )

    seen_ids: set[str] = set()
    annotators: set[str] = set()
    for row in rows:
        row_id = row.get("新编号", "") or None
        if row_id in seen_ids:
            issues.append(
                AnnotationIssue(row_id=row_id, field="新编号", message="duplicate row id")
            )
        elif row_id is not None:
            seen_ids.add(row_id)

        annotator = row.get("annotator_id", "").strip()
        if not annotator:
            issues.append(
                AnnotationIssue(row_id=row_id, field="annotator_id", message="value is required")
            )
        else:
            annotators.add(annotator)

        raw_verdict = row.get("human_verdict", "").strip()
        if not raw_verdict:
            issues.append(
                AnnotationIssue(row_id=row_id, field="human_verdict", message="value is required")
            )
            continue
        try:
            verdict = _verdict(raw_verdict)
        except ValueError as exc:
            issues.append(AnnotationIssue(row_id=row_id, field="human_verdict", message=str(exc)))
            continue
        _validate_conditional_fields(row, row_id, verdict, issues)

    if len(annotators) > 1:
        issues.append(
            AnnotationIssue(
                row_id=None,
                field="annotator_id",
                message="one file must contain exactly one annotator_id",
            )
        )
    annotator_id = next(iter(annotators)) if len(annotators) == 1 else None
    return AnnotationValidation(
        total_rows=len(rows),
        annotator_id=annotator_id,
        complete=not issues,
        issues=tuple(issues),
    )


def load_completed_annotations(path: str | Path) -> list[ClaimLabel]:
    """Load labels only after the completed table passes blind-annotation validation."""
    text = Path(path).read_text(encoding="utf-8")
    validation = validate_annotation_markdown(text)
    if not validation.complete:
        details = "; ".join(
            f"row {issue.row_id or '-'} {issue.field}: {issue.message}"
            for issue in validation.issues[:10]
        )
        raise ValueError(f"annotation table is incomplete: {details}")
    return [record.label for record in parse_real_labeled_markdown(text)]


def compute_iaa(annotation_paths: Sequence[str | Path]) -> AnnotationIAAReport:
    """Compute IAA for two or more complete, independently annotated tables."""
    if len(annotation_paths) < 2:
        raise ValueError("IAA requires at least two annotation files")
    label_sets = [load_completed_annotations(path) for path in annotation_paths]
    annotators = tuple(_single_annotator(labels) for labels in label_sets)
    if len(set(annotators)) != len(annotators):
        raise ValueError("annotation files must have distinct annotator_id values")

    maps = [{label.claim_id: label for label in labels} for labels in label_sets]
    claim_ids = set(maps[0])
    if any(set(labels) != claim_ids for labels in maps[1:]):
        raise ValueError("annotation files must contain the same claim ids")
    consensus_cem = {
        claim_id
        for claim_id in claim_ids
        if all(labels[claim_id].verdict is Verdict.CEM for labels in maps)
    }
    cem_sets = [[labels[claim_id] for claim_id in sorted(consensus_cem)] for labels in maps]
    metrics = _agreement_metrics(label_sets, cem_sets)
    diagnostics = _pairwise_verdict_diagnostics(label_sets, annotators)
    return AnnotationIAAReport(
        annotators=annotators,
        all_items=len(claim_ids),
        consensus_cem_items=len(consensus_cem),
        metrics=metrics,
        **diagnostics,
    )


def _pairwise_verdict_diagnostics(
    label_sets: list[list[ClaimLabel]],
    annotators: tuple[str, ...],
) -> dict[str, object]:
    """Return interpretable pairwise counts alongside kappa for exactly two raters."""
    if len(label_sets) != 2:
        return {}
    maps = [{label.claim_id: label for label in labels} for labels in label_sets]
    claim_ids = sorted(maps[0])
    categories = tuple(verdict.value for verdict in Verdict)
    prevalence = {
        annotators[index]: {
            category: sum(maps[index][claim_id].verdict.value == category for claim_id in claim_ids)
            for category in categories
        }
        for index in range(2)
    }
    confusion = {
        left: {
            right: sum(
                maps[0][claim_id].verdict.value == left and maps[1][claim_id].verdict.value == right
                for claim_id in claim_ids
            )
            for right in categories
        }
        for left in categories
    }
    positive_agreement: dict[str, float | None] = {}
    for category in categories:
        denominator = prevalence[annotators[0]][category] + prevalence[annotators[1]][category]
        positive_agreement[category] = (
            None if denominator == 0 else 2 * confusion[category][category] / denominator
        )
    return {
        "verdict_prevalence_by_annotator": prevalence,
        "verdict_confusion_matrix": confusion,
        "per_class_positive_agreement": positive_agreement,
        "disagreement_claim_ids": tuple(
            claim_id
            for claim_id in claim_ids
            if maps[0][claim_id].verdict is not maps[1][claim_id].verdict
        ),
    }


def _agreement_metrics(
    label_sets: list[list[ClaimLabel]],
    cem_sets: list[list[ClaimLabel]],
) -> tuple[IAAResult, ...]:
    if len(label_sets) == 2:
        metrics: list[IAAResult] = []
        for field, scoped in (
            ("verdict", label_sets),
            ("disclosure", cem_sets),
            ("cem_type", cem_sets),
        ):
            metrics.append(percent_agreement(scoped[0], scoped[1], field=field))
            metrics.append(cohen_kappa(scoped[0], scoped[1], field=field))
        return tuple(metrics)
    return (
        fleiss_kappa(_flatten(label_sets), field="verdict"),
        fleiss_kappa(_flatten(cem_sets), field="disclosure"),
        fleiss_kappa(_flatten(cem_sets), field="cem_type"),
    )


def _validate_conditional_fields(
    row: dict[str, str],
    row_id: str | None,
    verdict: Verdict,
    issues: list[AnnotationIssue],
) -> None:
    disclosure = row.get("human_disclosure", "").strip()
    cem_type = row.get("cem_type", "").strip()
    if verdict is Verdict.CEM and not disclosure:
        issues.append(
            AnnotationIssue(
                row_id=row_id,
                field="human_disclosure",
                message="value is required for CEM",
            )
        )
    elif disclosure:
        try:
            _explicit_disclosure(verdict, disclosure)
        except ValueError as exc:
            issues.append(
                AnnotationIssue(row_id=row_id, field="human_disclosure", message=str(exc))
            )
    if verdict is Verdict.CEM and not cem_type:
        issues.append(
            AnnotationIssue(row_id=row_id, field="cem_type", message="value is required for CEM")
        )
    elif cem_type:
        try:
            parsed = _explicit_cem_type(verdict, cem_type)
            if verdict is Verdict.CEM and parsed in {CEMType.NONE, CEMType.UNKNOWN}:
                raise ValueError("CEM requires a concrete cem_type, not NONE/UNKNOWN")
        except ValueError as exc:
            issues.append(AnnotationIssue(row_id=row_id, field="cem_type", message=str(exc)))


def _project_rows(text: str) -> tuple[list[str], list[dict[str, str]]]:
    header: list[str] | None = None
    rows: list[dict[str, str]] = []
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
            raise ValueError(f"row has {len(cells)} columns; expected {len(header)}")
        rows.append(dict(zip(header, cells, strict=True)))
    if header is None:
        raise ValueError("project label table header was not found")
    if not rows:
        raise ValueError("project label table contained no rows")
    return header, rows


def _render_row(cells: Iterable[str]) -> str:
    escaped = [str(cell).replace("|", "\\|") for cell in cells]
    return "| " + " | ".join(escaped) + " |"


def _single_annotator(labels: list[ClaimLabel]) -> str:
    annotators = {label.annotator_id for label in labels}
    if None in annotators or len(annotators) != 1:
        raise ValueError("each annotation file must contain exactly one non-empty annotator_id")
    annotator = next(iter(annotators))
    assert annotator is not None
    return annotator


def _flatten(label_sets: Iterable[Iterable[ClaimLabel]]) -> list[ClaimLabel]:
    return [label for labels in label_sets for label in labels]


def main(argv: list[str] | None = None) -> int:
    """Run the annotation template, validation, or IAA workflow."""
    parser = argparse.ArgumentParser(description="Prepare and evaluate blind CEM annotations")
    subparsers = parser.add_subparsers(dest="command", required=True)

    template = subparsers.add_parser("template", help="create a blind annotation template")
    template.add_argument("source", type=Path)
    template.add_argument("output", type=Path)
    template.add_argument("--annotator-id", required=True)

    validate = subparsers.add_parser("validate", help="validate one completed annotation table")
    validate.add_argument("annotation", type=Path)

    iaa = subparsers.add_parser("iaa", help="compute agreement across completed tables")
    iaa.add_argument("annotations", nargs="+", type=Path)
    iaa.add_argument("--out", type=Path)

    args = parser.parse_args(argv)
    if args.command == "template":
        rendered = render_blind_template(
            args.source.read_text(encoding="utf-8"),
            annotator_id=args.annotator_id,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
        return 0
    if args.command == "validate":
        result = validate_annotation_markdown(args.annotation.read_text(encoding="utf-8"))
        print(result.model_dump_json(indent=2))
        return 0 if result.complete else 1
    report = compute_iaa(args.annotations)
    rendered = report.model_dump_json(indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
