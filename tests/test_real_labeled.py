"""Loader tests for the hand-labeled real 186 markdown table."""

from __future__ import annotations

import pytest

from importlib import import_module

_real_labeled = import_module("0xreviewer.bench.real_labeled")
_rubric = import_module("0xreviewer.rubric")
_schema = import_module("0xreviewer.schema")

parse_real_labeled_markdown = _real_labeled.parse_real_labeled_markdown
summarize_real_labeled = _real_labeled.summarize_real_labeled
CEMType = _rubric.CEMType
DisclosureStatus = _rubric.DisclosureStatus
ClaimType = _schema.ClaimType
Verdict = _schema.Verdict


def _row(cells: list[str]) -> str:
    return "| " + " | ".join(cells) + " |"


_SAMPLE = "\n".join(
    [
        "# CEM 候选项目最终清单：186 个",
        "",
        "## 186 个候选项目",
        "",
        _row(
            [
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
            ]
        ),
        _row(["---", "---", "---", "---", "---", "---", "---", "---", "---", "---"]),
        _row(
            [
                "1",
                "Devpost",
                "Real AI",
                "Event A",
                "有名次",
                "https://devpost.com/a",
                "https://github.com/a/r",
                "Gemini API",
                "否",
                "real",
            ]
        ),
        _row(
            [
                "2",
                "ETHGlobal",
                "Ghost SDK",
                "Event B",
                "无名次",
                "https://ethglobal.com/b",
                "https://github.com/b/r",
                "Sponsor SDK",
                "是",
                "没有使用Sponsor SDK",
            ]
        ),
        _row(
            [
                "3",
                "Devpost",
                "Partial App",
                "Event C",
                "无名次",
                "https://devpost.com/c",
                "https://github.com/c/r",
                "Chrome API",
                "ambiguous",
                "主路径仍未闭合",
            ]
        ),
        _row(
            [
                "4",
                "ETHGlobal",
                "Honest App",
                "Event D",
                "无名次",
                "https://ethglobal.com/d",
                "https://github.com/d/r",
                "Chain contract",
                "是",
                "got stuck",
            ]
        ),
        "",
        "## 统计",
        "",
    ]
)


def test_parse_real_labeled_markdown_maps_labels() -> None:
    records = parse_real_labeled_markdown(_SAMPLE)

    assert len(records) == 4
    assert records[0].id == "real-labeled-001"
    assert records[0].claim.type is ClaimType.ML_MODEL
    assert records[0].label.verdict is Verdict.SUP
    assert records[1].label.verdict is Verdict.CEM
    # CEM without an honest-disclosure keyword stays UNCLEAR (never auto-accused as deceptive)
    assert records[1].label.disclosure is DisclosureStatus.UNCLEAR
    assert records[1].disclosure_provenance == "not_provided"
    assert records[1].label.cem_type is CEMType.DEAD_IMPORT
    assert records[1].cem_type_provenance == "inferred_from_evidence"
    assert records[2].label.verdict is Verdict.PART
    assert records[3].label.disclosure is DisclosureStatus.HONEST_INCOMPLETE
    assert records[3].disclosure_provenance == "inferred_from_evidence"
    assert records[3].label.cem_type is CEMType.UNKNOWN


def test_real_labeled_record_to_submission() -> None:
    record = parse_real_labeled_markdown(_SAMPLE)[1]
    submission = record.to_submission()

    assert submission.id == "real-labeled-002"
    assert submission.claims == (record.claim,)
    assert submission.meta["source"] == "ETHGlobal"
    assert submission.meta["repo_url"] == "https://github.com/b/r"


def test_summarize_real_labeled() -> None:
    summary = summarize_real_labeled(parse_real_labeled_markdown(_SAMPLE))

    assert summary.total == 4
    assert summary.verdict_counts == {"cem": 2, "part": 1, "sup": 1}
    assert summary.disclosure_counts == {"honest_incomplete": 1, "unclear": 1}
    assert summary.source_counts == {"Devpost": 2, "ETHGlobal": 2}


def test_real_labeled_parser_rejects_missing_header() -> None:
    with pytest.raises(ValueError, match="header"):
        parse_real_labeled_markdown("| bad | header |\n| --- | --- |\n| 1 | x |")


def test_real_labeled_parser_warns_on_skipped_rows() -> None:
    bad = _SAMPLE.replace("| 2 | ETHGlobal", "| 2a | ETHGlobal")

    with pytest.warns(UserWarning, match="non-numeric id"):
        records = parse_real_labeled_markdown(bad)

    assert len(records) == 3


def test_real_labeled_parser_uses_explicit_human_columns() -> None:
    sample = "\n".join(
        [
            _row(
                [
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
                    "human_disclosure",
                    "cem_type",
                    "annotator_id",
                ]
            ),
            _row(["---"] * 13),
            _row(
                [
                    "1",
                    "Devpost",
                    "Ghost",
                    "Event",
                    "无名次",
                    "https://devpost.com/a",
                    "https://github.com/a/r",
                    "Sponsor SDK",
                    "是",
                    "manual evidence",
                    "deceptive",
                    "dead_import",
                    "ann0",
                ]
            ),
        ]
    )

    record = parse_real_labeled_markdown(sample)[0]

    assert record.label.disclosure is DisclosureStatus.DECEPTIVE
    assert record.disclosure_provenance == "human_table"
    assert record.label.cem_type is CEMType.DEAD_IMPORT
    assert record.cem_type_provenance == "human_table"
    assert record.label.annotator_id == "ann0"
