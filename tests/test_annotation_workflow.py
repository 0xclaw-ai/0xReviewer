"""Blind human annotation and pairwise IAA reporting tests."""

from __future__ import annotations

from importlib import import_module
import json

_annotation = import_module("0xreviewer.bench.annotation")

_project_rows = _annotation._project_rows
_render_row = _annotation._render_row
compute_iaa = _annotation.compute_iaa
main = _annotation.main
render_blind_template = _annotation.render_blind_template
_HEADER = import_module("0xreviewer.bench.real_labeled")._HEADER


def _source() -> str:
    return "\n".join(
        (
            _render_row(_HEADER),
            _render_row(["---"] * len(_HEADER)),
            _render_row(
                [
                    "1",
                    "Devpost",
                    "One",
                    "Event",
                    "Finalist",
                    "https://example.test/one",
                    "https://github.com/example/one",
                    "Sponsor SDK",
                    "ghost",
                    "legacy evidence",
                ]
            ),
            _render_row(
                [
                    "2",
                    "Devpost",
                    "Two",
                    "Event",
                    "Finalist",
                    "https://example.test/two",
                    "https://github.com/example/two",
                    "Sponsor SDK",
                    "real",
                    "legacy evidence",
                ]
            ),
        )
    )


def _complete(template: str, *, second_is_cem: bool) -> str:
    header, rows = _project_rows(template)
    for index, row in enumerate(rows):
        is_cem = index == 0 or second_is_cem
        row["human_verdict"] = "ghost" if is_cem else "real"
        row["human_disclosure"] = "unclear" if is_cem else ""
        row["cem_type"] = "dead_import" if is_cem else ""
    return (
        "\n".join(
            (
                _render_row(header),
                _render_row(["---"] * len(header)),
                *(_render_row(row.values()) for row in rows),
            )
        )
        + "\n"
    )


def test_pairwise_iaa_includes_confusion_prevalence_and_conflicts(tmp_path) -> None:
    first = tmp_path / "a.md"
    second = tmp_path / "b.md"
    first.write_text(
        _complete(render_blind_template(_source(), annotator_id="a"), second_is_cem=False),
        encoding="utf-8",
    )
    second.write_text(
        _complete(render_blind_template(_source(), annotator_id="b"), second_is_cem=True),
        encoding="utf-8",
    )

    report = compute_iaa((first, second))
    assert report.all_items == 2
    assert report.verdict_confusion_matrix["sup"]["cem"] == 1
    assert report.verdict_prevalence_by_annotator["a"]["sup"] == 1
    assert report.per_class_positive_agreement["cem"] == 2 / 3
    assert report.disagreement_claim_ids == ("real-labeled-002-c0",)

    output = tmp_path / "iaa.json"
    assert main(["iaa", str(first), str(second), "--out", str(output)]) == 0
    assert json.loads(output.read_text(encoding="utf-8"))["all_items"] == 2
