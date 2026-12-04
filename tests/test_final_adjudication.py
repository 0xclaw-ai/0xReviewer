from __future__ import annotations

import hashlib
from importlib import import_module
import json
from pathlib import Path

import pytest

_annotation = import_module("0xreviewer.bench.annotation")
_final_adjudication = import_module("0xreviewer.harness.final_adjudication")

ANNOTATION_COLUMNS = _annotation.ANNOTATION_COLUMNS
_render_row = _annotation._render_row
load_completed_annotations = _annotation.load_completed_annotations
_HEADER = import_module("0xreviewer.bench.real_labeled")._HEADER
build_adjudicated_reference = _final_adjudication.build_adjudicated_reference
validate_adjudicated_scoring_inputs = _final_adjudication.validate_adjudicated_scoring_inputs
Verdict = import_module("0xreviewer.schema").Verdict


def _annotation_table(annotator: str, verdicts: tuple[str, str]) -> str:
    header = [*_HEADER, *ANNOTATION_COLUMNS]
    rows = []
    for row_id, verdict in zip(("2", "3"), verdicts, strict=True):
        base = [
            row_id,
            "source",
            f"project-{row_id}",
            "event",
            "award",
            f"https://example.test/{row_id}",
            f"https://github.com/example/{row_id}",
            "claimed dependency",
            "",
            "",
        ]
        rows.append(
            _render_row(
                [*base, verdict, "", "", annotator, f"evidence for {row_id}"]
            )
        )
    return "\n".join(
        (
            "# annotation",
            "",
            _render_row(header),
            _render_row(["---"] * len(header)),
            *rows,
            "",
        )
    )


def _adjudication_table() -> str:
    header = [f"column-{index}" for index in range(12)]
    rows = (
        [
            "2",
            "project-2",
            "url",
            "repo",
            "claim",
            "否",
            "否",
            "否",
            "",
            "",
            "codex-third-adjudicator",
            "evidence=repo0:a.py:1; observation=called; rationale=supported",
        ],
        [
            "3",
            "project-3",
            "url",
            "repo",
            "claim",
            "否",
            "部分",
            "部分",
            "",
            "",
            "codex-third-adjudicator",
            "evidence=repo0:b.py:2; observation=partial; rationale=incomplete",
        ],
    )
    return "\n".join(
        (
            "# adjudication",
            "",
            "> `adjudicator_id=codex-third-adjudicator`",
            "",
            _render_row(header),
            _render_row(["---"] * len(header)),
            *(_render_row(row) for row in rows),
            "",
        )
    )


def test_builds_distinct_human_adjudicated_reference(tmp_path: Path) -> None:
    rater_a = tmp_path / "a.md"
    rater_b = tmp_path / "b.md"
    source = tmp_path / "source.md"
    normalized = tmp_path / "normalized.md"
    labels = tmp_path / "labels.md"
    receipt = tmp_path / "receipt.json"
    rater_a.write_text(_annotation_table("rater-a", ("否", "否")), encoding="utf-8")
    rater_b.write_text(_annotation_table("rater-b", ("否", "部分")), encoding="utf-8")
    source.write_text(_adjudication_table(), encoding="utf-8")

    result = build_adjudicated_reference(
        rater_a_path=rater_a,
        rater_b_path=rater_b,
        adjudication_path=source,
        normalized_adjudication_path=normalized,
        labels_out_path=labels,
        receipt_path=receipt,
        adjudicator_id="human-third-adjudicator",
        human_provenance_confirmed=True,
        expected_rows=2,
    )

    assert result["passed"] is True
    assert result["agreement_rows"] == 1
    assert result["conflict_rows"] == 1
    assert result["conflict_resolution_counts"] == {"rater_b": 1}
    assert result["final_verdict_counts"] == {"part": 1, "sup": 1}
    assert "codex-third-adjudicator" not in normalized.read_text(encoding="utf-8")
    final_labels = load_completed_annotations(labels)
    assert [label.verdict for label in final_labels] == [Verdict.SUP, Verdict.PART]
    assert {label.annotator_id for label in final_labels} == {"human-third-adjudicator"}

    labels_hash = hashlib.sha256(labels.read_bytes()).hexdigest()
    audit = tmp_path / "audit.json"
    audit.write_text(
        json.dumps(
                {
                    "passed": True,
                    "formal_gold": True,
                    "issues": [],
                "labels_sha256": labels_hash,
                "receipt_sha256": "a" * 64,
            }
        ),
        encoding="utf-8",
    )
    validated = validate_adjudicated_scoring_inputs(
        labels_path=labels,
        adjudication_receipt_path=receipt,
        ground_truth_audit_path=audit,
    )
    assert validated["adjudication"]["adjudicator_id"] == "human-third-adjudicator"


def test_rejects_formatter_as_adjudicator(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="distinct human"):
        build_adjudicated_reference(
            rater_a_path=tmp_path / "a.md",
            rater_b_path=tmp_path / "b.md",
            adjudication_path=tmp_path / "source.md",
            normalized_adjudication_path=tmp_path / "normalized.md",
            labels_out_path=tmp_path / "labels.md",
            receipt_path=tmp_path / "receipt.json",
            adjudicator_id="human-third-adjudicator",
            human_provenance_confirmed=False,
            expected_rows=2,
        )
