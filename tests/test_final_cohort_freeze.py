"""Final-cohort sampling and reuse-group exclusion tests."""

from __future__ import annotations

import hashlib
from importlib import import_module
import json

import pytest

_real_labeled = import_module("0xreviewer.bench.real_labeled")
_final_cohort_freeze = import_module("0xreviewer.harness.final_cohort_freeze")

_render_row = import_module("0xreviewer.bench.annotation")._render_row
_HEADER = _real_labeled._HEADER
parse_real_labeled_markdown = _real_labeled.parse_real_labeled_markdown
RELATIONSHIP_SCHEMA_VERSION = _final_cohort_freeze.RELATIONSHIP_SCHEMA_VERSION
_assign_cohorts = _final_cohort_freeze._assign_cohorts
_enforce_repository_availability = _final_cohort_freeze._enforce_repository_availability
freeze_final_cohorts = _final_cohort_freeze.freeze_final_cohorts
seal_final_predictions = _final_cohort_freeze.seal_final_predictions


def _dataset_text(*, cem_ids: set[int] | None = None) -> str:
    cem_ids = cem_ids or set()
    rows = [_render_row(_HEADER), _render_row(["---"] * len(_HEADER))]
    for index in range(1, 9):
        rows.append(
            _render_row(
                [
                    str(index),
                    "Devpost",
                    f"Project {index}",
                    "Event",
                    "Finalist",
                    f"https://example.test/{index}",
                    f"https://github.com/example/repo-{index}",
                    "Sponsor SDK",
                    "ghost" if index in cem_ids else "real",
                    "legacy development note",
                ]
            )
        )
    return "\n".join(rows) + "\n"


def _records(*, cem_ids: set[int] | None = None):
    return parse_real_labeled_markdown(_dataset_text(cem_ids=cem_ids))


def _relationships():
    rows = []
    for index in range(1, 9):
        canonical = f"https://github.com/example/repo-{index}"
        rows.append(
            {
                "canonical_url": canonical,
                "status": "resolved",
                "network_root_url": (
                    "https://github.com/upstream/shared" if index in {1, 2} else canonical
                ),
            }
        )
    return rows


def test_final_cohorts_exclude_complete_development_reuse_group() -> None:
    assignments, _projects, summary = _assign_cohorts(
        _records(),
        _relationships(),
        development_ids={"real-labeled-001"},
        prevalence_size=2,
        seed=20260722,
    )
    by_id = {row["submission_id"]: row for row in assignments}

    assert by_id["real-labeled-001"]["cohort"] == "excluded"
    assert by_id["real-labeled-002"]["cohort"] == "excluded"
    assert by_id["real-labeled-002"]["exclusion_reason"] == (
        "development_touched_reuse_group"
    )
    assert summary["prevalence_project_count"] == 2
    assert summary["accuracy_project_count"] == 4
    assert summary["cohorts_disjoint"] is True


def test_final_cohort_assignment_is_independent_of_legacy_verdicts() -> None:
    common = {
        "development_ids": {"real-labeled-001"},
        "prevalence_size": 2,
        "seed": 20260722,
    }
    first, _projects, _summary = _assign_cohorts(
        _records(cem_ids={3, 4}),
        _relationships(),
        **common,
    )
    second, _projects, _summary = _assign_cohorts(
        _records(cem_ids={5, 6, 7, 8}),
        _relationships(),
        **common,
    )

    assert [(row["submission_id"], row["cohort"]) for row in first] == [
        (row["submission_id"], row["cohort"]) for row in second
    ]


def test_freeze_hashes_method_config_and_emits_blind_templates(tmp_path) -> None:
    dataset = tmp_path / "final_186.md"
    dataset.write_text(_dataset_text(), encoding="utf-8")
    relationships = tmp_path / "relationships.json"
    relationships.write_text(
        json.dumps(
            {
                "schema_version": RELATIONSHIP_SCHEMA_VERSION,
                "dataset_sha256": hashlib.sha256(dataset.read_bytes()).hexdigest(),
                "relationships": _relationships(),
            }
        ),
        encoding="utf-8",
    )
    method_config = tmp_path / "method_config.json"
    method_config.write_text(
        '{"schema_version":"test-methods-v1","methods":[{"method_id":"m1"}]}\n',
        encoding="utf-8",
    )

    manifest = freeze_final_cohorts(
        dataset_path=dataset,
        relationships_path=relationships,
        development_annotation_paths=(),
        method_config_path=method_config,
        out_dir=tmp_path / "freeze",
        prevalence_size=2,
        seed=7,
    )

    assert manifest["artifacts"]["method_config.json"]["sha256"] == hashlib.sha256(
        method_config.read_bytes()
    ).hexdigest()
    assert manifest["legacy_verdict_fields_used_for_selection"] is False
    assert manifest["publication_ready"] is False
    assert (tmp_path / "freeze" / "prevalence-human-rater-b.blank.md").is_file()

    assignment_rows = [
        json.loads(line)
        for line in (tmp_path / "freeze" / "cohort_assignments.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    specs = []
    for cohort in ("prevalence", "accuracy"):
        path = tmp_path / f"m1-{cohort}.jsonl"
        path.write_text(
            "".join(
                json.dumps(
                    {"submission_id": row["submission_id"], "verdict": "inc"}
                )
                + "\n"
                for row in assignment_rows
                if row["cohort"] == cohort
            ),
            encoding="utf-8",
        )
        specs.append(("m1", cohort, path))

    seal = seal_final_predictions(
        freeze_manifest_path=tmp_path / "freeze" / "freeze_manifest.json",
        prediction_specs=specs,
        out_path=tmp_path / "prediction-seal.json",
        workspace_root=tmp_path,
    )
    assert seal["formal_label_accessed"] is False
    assert len(seal["predictions"]) == 2


def test_repository_availability_forces_inc_without_removing_row() -> None:
    availability = {
        "real-labeled-001": {
            "submission_id": "real-labeled-001",
            "repository_status": "unavailable_submission_time",
            "forced_inc_method_ids": ["repo_method"],
            "cohort_assignment_unchanged": True,
            "included_in_metric_denominator": True,
        }
    }
    with pytest.raises(ValueError, match="must be INC"):
        _enforce_repository_availability(
            [{"submission_id": "real-labeled-001", "verdict": "sup"}],
            method_id="repo_method",
            availability_by_id=availability,
        )
    _enforce_repository_availability(
        [{"submission_id": "real-labeled-001", "verdict": "inc"}],
        method_id="repo_method",
        availability_by_id=availability,
    )
    _enforce_repository_availability(
        [{"submission_id": "real-labeled-001", "verdict": "sup"}],
        method_id="always_sup",
        availability_by_id=availability,
    )


def test_formal_prediction_seal_requires_availability_manifest(tmp_path) -> None:
    dataset = tmp_path / "final_186.md"
    dataset.write_text(_dataset_text(), encoding="utf-8")
    relationships = tmp_path / "relationships.json"
    relationships.write_text(
        json.dumps(
            {
                "schema_version": RELATIONSHIP_SCHEMA_VERSION,
                "dataset_sha256": hashlib.sha256(dataset.read_bytes()).hexdigest(),
                "relationships": _relationships(),
            }
        ),
        encoding="utf-8",
    )
    method_config = tmp_path / "method_config.json"
    method_config.write_text(
        json.dumps(
            {
                "formal_inference_requires_verified_repo_pins": True,
                "methods": [{"method_id": "repo_method", "source_access": "repository"}],
            }
        ),
        encoding="utf-8",
    )
    freeze_final_cohorts(
        dataset_path=dataset,
        relationships_path=relationships,
        development_annotation_paths=(),
        method_config_path=method_config,
        out_dir=tmp_path / "freeze",
        prevalence_size=2,
        seed=7,
    )
    assignments = [
        json.loads(line)
        for line in (tmp_path / "freeze" / "cohort_assignments.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    specs = []
    for cohort in ("prevalence", "accuracy"):
        path = tmp_path / f"repo_method-{cohort}.jsonl"
        path.write_text(
            "".join(
                json.dumps({"submission_id": row["submission_id"], "verdict": "inc"})
                + "\n"
                for row in assignments
                if row["cohort"] == cohort
            ),
            encoding="utf-8",
        )
        specs.append(("repo_method", cohort, path))
    with pytest.raises(ValueError, match="requires a frozen repository availability"):
        seal_final_predictions(
            freeze_manifest_path=tmp_path / "freeze" / "freeze_manifest.json",
            prediction_specs=specs,
            out_path=tmp_path / "prediction-seal.json",
            workspace_root=tmp_path,
        )
