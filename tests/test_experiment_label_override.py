"""A completed human table can score a fixed split without becoming formal gold."""

from __future__ import annotations

from importlib import import_module

_annotation = import_module("0xreviewer.bench.annotation")
_real_labeled = import_module("0xreviewer.bench.real_labeled")

_project_rows = _annotation._project_rows
_render_row = _annotation._render_row
render_blind_template = _annotation.render_blind_template
_HEADER = _real_labeled._HEADER
parse_real_labeled_markdown = _real_labeled.parse_real_labeled_markdown
build_split_manifest = import_module("0xreviewer.bench.splits").build_split_manifest
run_experiment = import_module("0xreviewer.harness.experiment").run_experiment


def _dataset() -> str:
    lines = [_render_row(_HEADER), _render_row(["---"] * len(_HEADER))]
    for index in range(1, 11):
        lines.append(
            _render_row(
                [
                    str(index),
                    "Devpost",
                    f"Project {index}",
                    "Event",
                    "Finalist",
                    f"https://example.test/p/{index}",
                    f"https://github.com/example/r{index}",
                    "DeepSeek API",
                    "real",
                    "legacy evidence",
                ]
            )
        )
    return "\n".join(lines) + "\n"


def _completed(source: str) -> str:
    records = parse_real_labeled_markdown(source)
    selected = build_split_manifest(records, seed=0).records_for("test")
    raw_ids = {str(int(item.submission_id.rsplit("-", 1)[-1])) for item in selected}
    template = render_blind_template(
        source,
        annotator_id="screened-rater",
        included_row_ids=raw_ids,
    )
    header, rows = _project_rows(template)
    for index, row in enumerate(rows):
        if index == 0:
            row["human_verdict"] = "ghost"
            row["human_disclosure"] = "unclear"
            row["cem_type"] = "dead_import"
        else:
            row["human_verdict"] = "partial"
        row["annotation_notes"] = "independent manual review"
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


def test_run_experiment_scores_with_aligned_single_rater_labels(tmp_path) -> None:
    dataset = tmp_path / "final_186.md"
    labels = tmp_path / "human.completed.md"
    dataset.write_text(_dataset(), encoding="utf-8")
    labels.write_text(_completed(_dataset()), encoding="utf-8")

    result = run_experiment(
        dataset_path=dataset,
        split_name="test",
        judge_ids=("static_linter",),
        out_dir=tmp_path / "run",
        repo_cache_dir=tmp_path / "repos",
        clone_repos=False,
        labels_path=labels,
    )

    assert result.manifest.scoring_label_status == "single_rater_provisional"
    assert result.manifest.scoring_annotator_ids == ("screened-rater",)
    assert result.manifest.scoring_label_counts == {"cem": 1, "part": 1}
    assert result.manifest.formal_gold is False
    assert result.manifest.publication_eligible is False
    assert result.metrics["static_linter"].confusion["cem"]["inc"] == 1
    assert result.metrics["static_linter"].confusion["part"]["inc"] == 1
    assert len((tmp_path / "run" / "scoring_labels.jsonl").read_text().splitlines()) == 2


def test_completed_subset_can_be_run_directly_as_all_records(tmp_path) -> None:
    completed = tmp_path / "human.completed.md"
    completed.write_text(_completed(_dataset()), encoding="utf-8")

    result = run_experiment(
        dataset_path=completed,
        split_name="all",
        judge_ids=("always_sup",),
        out_dir=tmp_path / "run-all",
        repo_cache_dir=tmp_path / "repos-all",
        clone_repos=False,
        labels_path=completed,
    )

    assert result.manifest.canonical_split == "all"
    assert result.manifest.judges[0].row_count == 2
    assert (tmp_path / "run-all" / "all__always_sup.jsonl").is_file()
    assert (tmp_path / "run-all" / "all__always_sup.metrics.json").is_file()
