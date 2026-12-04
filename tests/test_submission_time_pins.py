"""Submission-time deadline and repository pin tests."""

from __future__ import annotations

from datetime import datetime
from importlib import import_module
import json

import pytest

_submission_time_pins = import_module("0xreviewer.harness.submission_time_pins")

_extract_devpost_event_url = _submission_time_pins._extract_devpost_event_url
_extract_ethglobal_event_url = _submission_time_pins._extract_ethglobal_event_url
_extract_unique_datetime = _submission_time_pins._extract_unique_datetime
freeze_cohort_repository_availability = _submission_time_pins.freeze_cohort_repository_availability
resolve_submission_time_pins = _submission_time_pins.resolve_submission_time_pins
verify_cohort_repository_availability = _submission_time_pins.verify_cohort_repository_availability
verify_submission_time_pin_bundle = _submission_time_pins.verify_submission_time_pin_bundle


def test_extracts_only_official_machine_readable_deadlines() -> None:
    devpost_project = (
        '<a href="https://help.devpost.com/">Help</a>'
        '<a href="https://challenge.devpost.com/">Example Challenge</a>'
    )
    assert _extract_devpost_event_url(devpost_project, "Example Challenge") == (
        "https://challenge.devpost.com/"
    )
    assert _extract_unique_datetime(
        '{"startDate":"2026-01-01T00:00:00Z",'
        '"endDate":"2026-02-01T17:00:00-05:00"}',
        "endDate",
    ) == datetime.fromisoformat("2026-02-01T17:00:00-05:00")

    ethglobal_project = '<a href="/events/test-event">ETHGlobal Test</a>'
    assert _extract_ethglobal_event_url(
        ethglobal_project, "https://ethglobal.com/showcase/example"
    ) == "https://ethglobal.com/events/test-event"
    assert _extract_unique_datetime(
        r'{\"submissionDeadline\":\"2026-03-04T12:00:00.000Z\"}',
        "submissionDeadline",
    ) == datetime.fromisoformat("2026-03-04T12:00:00+00:00")


def test_ambiguous_deadline_fails_closed() -> None:
    with pytest.raises(ValueError, match="2 distinct endDate"):
        _extract_unique_datetime(
            '{"endDate":"2026-01-01T00:00:00Z",'
            '"endDate":"2026-01-02T00:00:00Z"}',
            "endDate",
        )


def test_resolve_and_verify_complete_pin_bundle(tmp_path) -> None:
    projects = tmp_path / "projects.jsonl"
    projects.write_text(
        json.dumps(
            {
                "submission_id": "real-labeled-001",
                "event": "Example Challenge",
                "source": "Devpost",
                "project_url": "https://devpost.com/software/example",
                "repo_urls": ["https://github.com/example/project"],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    pages = {
        "https://devpost.com/software/example": (
            '<a href="https://challenge.devpost.com/">Example Challenge</a>'
        ),
        "https://challenge.devpost.com/": (
            '{"startDate":"2026-01-01T00:00:00Z",'
            '"endDate":"2026-02-01T22:00:00Z"}'
        ),
    }

    def fetch(url: str) -> str:
        return pages[url]

    def lookup(spec, deadline, token):
        assert spec.canonical_url == "https://github.com/example/project"
        assert deadline == datetime.fromisoformat("2026-02-01T22:00:00+00:00")
        assert token == "test-token"
        return {
            "commit_sha": "a" * 40,
            "commit_timestamp": "2026-02-01T21:59:00+00:00",
            "commit_history_source": (
                "https://api.github.com/repos/example/project/commits?"
                "until=2026-02-01T22%3A00%3A00Z&per_page=1"
            ),
        }

    manifest = resolve_submission_time_pins(
        project_manifest_path=projects,
        out_dir=tmp_path / "pins",
        github_token="test-token",
        fetch_text=fetch,
        commit_lookup=lookup,
    )
    assert manifest["complete"] is True
    assert manifest["verified_submission_time_repo_pin_count"] == 1
    assert manifest["current_head_used_as_submission_pin"] is False

    receipt = verify_submission_time_pin_bundle(
        manifest_path=tmp_path / "pins" / "pin_manifest.json",
        workspace_root=tmp_path,
    )
    assert receipt["complete"] is True
    assert receipt["verified_submission_time_repo_pin_count"] == 1


def test_unresolved_event_never_creates_a_repo_pin(tmp_path) -> None:
    projects = tmp_path / "projects.jsonl"
    projects.write_text(
        json.dumps(
            {
                "submission_id": "real-labeled-001",
                "event": "Example Challenge",
                "source": "Devpost",
                "project_url": "https://devpost.com/software/example",
                "repo_urls": ["https://github.com/example/project"],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    manifest = resolve_submission_time_pins(
        project_manifest_path=projects,
        out_dir=tmp_path / "pins",
        github_token=None,
        fetch_text=lambda _url: "<html>no official challenge link</html>",
        commit_lookup=lambda *_args: pytest.fail("commit lookup must not run"),
    )
    assert manifest["complete"] is False
    assert manifest["verified_submission_time_repo_pin_count"] == 0
    assert manifest["repo_pin_failure_count"] == 1
    assert (tmp_path / "pins" / "repo_pins_v1.jsonl").read_text() == ""


def test_availability_keeps_unpinned_project_in_original_cohort(tmp_path) -> None:
    projects = tmp_path / "projects.jsonl"
    project_rows = [
        {
            "submission_id": "real-labeled-001",
            "claim_id": "real-labeled-001-c0",
            "event": "Example Challenge",
            "source": "Devpost",
            "project_url": "https://devpost.com/software/one",
            "repo_urls": ["https://github.com/example/one"],
        },
        {
            "submission_id": "real-labeled-002",
            "claim_id": "real-labeled-002-c0",
            "event": "Example Challenge",
            "source": "Devpost",
            "project_url": "https://devpost.com/software/two",
            "repo_urls": ["https://github.com/example/two"],
        },
    ]
    projects.write_text(
        "".join(json.dumps(row) + "\n" for row in project_rows), encoding="utf-8"
    )
    pages = {
        project_rows[0]["project_url"]: (
            '<a href="https://challenge.devpost.com/">Example Challenge</a>'
        ),
        project_rows[1]["project_url"]: (
            '<a href="https://challenge.devpost.com/">Example Challenge</a>'
        ),
        "https://challenge.devpost.com/": '{"endDate":"2026-02-01T22:00:00Z"}',
    }

    def lookup(spec, _deadline, _token):
        if spec.repo == "two":
            raise ValueError("no commit exists at or before the verified deadline")
        return {
            "commit_sha": "a" * 40,
            "commit_timestamp": "2026-02-01T21:59:00+00:00",
            "commit_history_source": (
                "https://api.github.com/repos/example/one/commits?"
                "until=2026-02-01T22%3A00%3A00Z&per_page=1"
            ),
        }

    pin_manifest = resolve_submission_time_pins(
        project_manifest_path=projects,
        out_dir=tmp_path / "pins",
        github_token=None,
        fetch_text=lambda url: pages[url],
        commit_lookup=lookup,
    )
    assert pin_manifest["complete"] is False

    assignments = tmp_path / "assignments.jsonl"
    assignments.write_text(
        "".join(
            json.dumps(
                {
                    "submission_id": row["submission_id"],
                    "cohort": "prevalence" if index == 0 else "accuracy",
                    "reuse_group_id": f"reuse:{index}",
                }
            )
            + "\n"
            for index, row in enumerate(project_rows)
        ),
        encoding="utf-8",
    )
    methods = tmp_path / "methods.json"
    methods.write_text(
        json.dumps(
            {
                "formal_inference_requires_verified_repo_pins": True,
                "methods": [
                    {"method_id": "always_sup", "source_access": "none"},
                    {"method_id": "repo_method", "source_access": "full repository"},
                ],
            }
        ),
        encoding="utf-8",
    )
    manifest = freeze_cohort_repository_availability(
        pin_manifest_path=tmp_path / "pins" / "pin_manifest.json",
        cohort_assignments_path=assignments,
        method_config_path=methods,
        out_dir=tmp_path / "availability",
        workspace_root=tmp_path,
    )
    assert manifest["coverage"]["overall"]["project_count"] == 2
    assert manifest["coverage"]["overall"]["repository_unavailable_project_count"] == 1

    receipt = verify_cohort_repository_availability(
        manifest_path=tmp_path / "availability" / "availability_manifest.json",
        workspace_root=tmp_path,
    )
    assert receipt["unavailable_submission_ids"] == ["real-labeled-002"]
    rows = [
        json.loads(line)
        for line in (tmp_path / "availability" / "cohort_repository_availability.jsonl")
        .read_text()
        .splitlines()
    ]
    unavailable = next(row for row in rows if row["submission_id"] == "real-labeled-002")
    assert unavailable["cohort"] == "accuracy"
    assert unavailable["cohort_assignment_unchanged"] is True
    assert unavailable["included_in_metric_denominator"] is True
    assert unavailable["forced_inc_method_ids"] == ["repo_method"]
