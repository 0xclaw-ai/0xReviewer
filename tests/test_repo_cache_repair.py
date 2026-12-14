"""Regression tests for incomplete cached Git worktrees."""

from __future__ import annotations

from importlib import import_module
import json
from pathlib import Path
import subprocess

import pytest

_repos = import_module("0xreviewer.bench.repos")
_schema = import_module("0xreviewer.schema")

repos_module = import_module("0xreviewer.bench.repos")
PredictionRecord = import_module("0xreviewer.bench.prediction_manifest").PredictionRecord
RealLabeledRecord = import_module("0xreviewer.bench.real_labeled").RealLabeledRecord
repository_snapshot_error = import_module("0xreviewer.bench.repo_pins").repository_snapshot_error
RepoSpec = _repos.RepoSpec
_materialize_pinned_repo = _repos._materialize_pinned_repo
_repair_existing_repository = _repos._repair_existing_repository
materialize_pinned_repos_for_records = _repos.materialize_pinned_repos_for_records
ClaimLabel = import_module("0xreviewer.rubric").ClaimLabel
Claim = _schema.Claim
ClaimType = _schema.ClaimType
Verdict = _schema.Verdict


def _git(root: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-C", str(root), *args],
        check=True,
        capture_output=True,
        text=True,
    )


def _git_output(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(root), *args],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def test_repair_restores_a_tracked_file_missing_from_worktree(tmp_path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init")
    _git(repo, "config", "user.email", "test@example.invalid")
    _git(repo, "config", "user.name", "Test User")
    source = repo / "src" / "main.py"
    source.parent.mkdir()
    source.write_text("print('restored')\n", encoding="utf-8")
    _git(repo, "add", "src/main.py")
    _git(repo, "commit", "-m", "fixture")
    source.unlink()

    errors = _repair_existing_repository(
        repo,
        clone_submodules=False,
        timeout_seconds=30,
    )

    assert errors == []
    assert source.read_text(encoding="utf-8") == "print('restored')\n"


def test_fresh_pinned_clone_populates_worktree_when_pin_equals_origin_head(tmp_path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    _git(source, "init")
    _git(source, "config", "user.email", "test@example.invalid")
    _git(source, "config", "user.name", "Test User")
    tracked = source / "src" / "main.py"
    tracked.parent.mkdir()
    tracked.write_text("print('materialized')\n", encoding="utf-8")
    _git(source, "add", "src/main.py")
    _git(source, "commit", "-m", "fixture")
    pin = _git_output(source, "rev-parse", "HEAD")
    checkout = tmp_path / "cache" / "real-labeled-001" / "0"

    row = _materialize_pinned_repo(
        "real-labeled-001",
        0,
        RepoSpec(
            original_url=str(source),
            canonical_url=str(source),
            owner="fixture",
            repo="source",
        ),
        checkout,
        pin,
        30,
    )

    assert row.status == "available", row.error
    assert _git_output(checkout, "rev-parse", "HEAD") == pin
    assert (checkout / "src" / "main.py").read_text(encoding="utf-8") == ("print('materialized')\n")
    assert _git_output(checkout, "status", "--porcelain=v1") == ""
    assert repository_snapshot_error(checkout) is None


def test_existing_no_checkout_cache_populates_when_head_already_matches_pin(tmp_path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    _git(source, "init")
    _git(source, "config", "user.email", "test@example.invalid")
    _git(source, "config", "user.name", "Test User")
    tracked = source / "main.py"
    tracked.write_text("print('legacy cache')\n", encoding="utf-8")
    _git(source, "add", "main.py")
    _git(source, "commit", "-m", "fixture")
    pin = _git_output(source, "rev-parse", "HEAD")
    checkout = tmp_path / "cache" / "real-labeled-001" / "0"
    checkout.parent.mkdir(parents=True)
    subprocess.run(
        ["git", "clone", "--no-checkout", str(source), str(checkout)],
        check=True,
        capture_output=True,
        text=True,
    )
    assert _git_output(checkout, "rev-parse", "HEAD") == pin
    assert not (checkout / "main.py").exists()

    row = _materialize_pinned_repo(
        "real-labeled-001",
        0,
        RepoSpec(
            original_url=str(source),
            canonical_url=str(source),
            owner="fixture",
            repo="source",
        ),
        checkout,
        pin,
        30,
    )

    assert row.status == "available", row.error
    assert (checkout / "main.py").read_text(encoding="utf-8") == ("print('legacy cache')\n")
    assert repository_snapshot_error(checkout) is None


def test_existing_dirty_cache_fails_closed_without_overwriting_changes(tmp_path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    _git(source, "init")
    _git(source, "config", "user.email", "test@example.invalid")
    _git(source, "config", "user.name", "Test User")
    tracked = source / "main.py"
    tracked.write_text("print('pinned')\n", encoding="utf-8")
    _git(source, "add", "main.py")
    _git(source, "commit", "-m", "fixture")
    pin = _git_output(source, "rev-parse", "HEAD")
    checkout = tmp_path / "cache" / "real-labeled-001" / "0"
    checkout.parent.mkdir(parents=True)
    subprocess.run(
        ["git", "clone", str(source), str(checkout)],
        check=True,
        capture_output=True,
        text=True,
    )
    changed = checkout / "main.py"
    changed.write_text("print('local change')\n", encoding="utf-8")

    row = _materialize_pinned_repo(
        "real-labeled-001",
        0,
        RepoSpec(
            original_url=str(source),
            canonical_url=str(source),
            owner="fixture",
            repo="source",
        ),
        checkout,
        pin,
        30,
    )

    assert row.status == "unavailable"
    assert row.error and "working_tree_dirty_or_untracked" in row.error
    assert changed.read_text(encoding="utf-8") == "print('local change')\n"


def test_materialize_pinned_repo_rewinds_existing_cache_to_exact_commit(tmp_path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    _git(source, "init")
    _git(source, "config", "user.email", "test@example.invalid")
    _git(source, "config", "user.name", "Test User")
    tracked = source / "value.txt"
    tracked.write_text("at-deadline\n", encoding="utf-8")
    _git(source, "add", "value.txt")
    _git(source, "commit", "-m", "deadline")
    deadline_sha = _git_output(source, "rev-parse", "HEAD")
    tracked.write_text("current-head\n", encoding="utf-8")
    _git(source, "commit", "-am", "later")

    cache = tmp_path / "cache"
    checkout = cache / "real-labeled-001" / "0"
    checkout.parent.mkdir(parents=True)
    # Clone the cache with the line-ending settings the materializer uses, not the machine's
    # (Git for Windows defaults to core.autocrlf=true, which would read as a local change).
    subprocess.run(
        ["git", "-c", "core.autocrlf=false", "-c", "core.eol=lf", "clone"]
        + [str(source), str(checkout)],
        check=True,
        capture_output=True,
        text=True,
    )
    _git(checkout, "remote", "set-url", "origin", "https://github.com/example/project")
    record = RealLabeledRecord(
        id="real-labeled-001",
        source="Devpost",
        project="Example",
        event="Event",
        award_status="none",
        project_url="https://example.com/project",
        repo_url="https://github.com/example/project",
        dependency_clues="example-sdk",
        raw_cem="否",
        claim=Claim(
            id="real-labeled-001-c0",
            type=ClaimType.SDK,
            dependency="example-sdk",
            text="example-sdk",
        ),
        label=ClaimLabel(
            submission_id="real-labeled-001",
            claim_id="real-labeled-001-c0",
            verdict=Verdict.SUP,
        ),
    )
    pins = tmp_path / "pins.jsonl"
    pins.write_text(
        json.dumps(
            {
                "schema_version": "repo-pin-v1",
                "submission_id": record.id,
                "repo_url": record.repo_url,
                "commit_sha": deadline_sha,
                "commit_timestamp": "2025-01-01T00:00:00Z",
                "submission_deadline": "2025-01-02T00:00:00Z",
                "deadline_source": "https://example.com/deadline",
                "commit_history_source": "https://example.com/history",
                "selection_rule": "latest commit at or before verified deadline",
                "verified_submission_time": True,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    rows = materialize_pinned_repos_for_records(
        [record],
        cache,
        repo_pins_path=pins,
        workers=1,
    )

    assert len(rows) == 1
    assert rows[0].status == "available"
    assert _git_output(checkout, "rev-parse", "HEAD") == deadline_sha
    assert tracked.read_text(encoding="utf-8") == "current-head\n"
    assert (checkout / "value.txt").read_text(encoding="utf-8") == "at-deadline\n"


def test_snapshot_validator_accepts_clean_crlf_projection_via_git_filters(tmp_path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init")
    _git(repo, "config", "user.email", "test@example.invalid")
    _git(repo, "config", "user.name", "Test User")
    (repo / ".gitattributes").write_text("*.txt text eol=crlf\n", encoding="utf-8")
    tracked = repo / "fixture.txt"
    tracked.write_text("first\nsecond\n", encoding="utf-8", newline="\n")
    _git(repo, "add", ".gitattributes", "fixture.txt")
    _git(repo, "commit", "-m", "fixture")
    tracked.unlink()
    _git(repo, "checkout", "--", "fixture.txt")

    assert tracked.read_bytes() == b"first\r\nsecond\r\n"
    assert _git_output(repo, "status", "--porcelain=v1") == ""
    assert repository_snapshot_error(repo) is None


def test_snapshot_validator_separates_static_lfs_policy_from_execution(tmp_path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init")
    _git(repo, "config", "user.email", "test@example.invalid")
    _git(repo, "config", "user.name", "Test User")
    pointer = repo / "model.onnx"
    pointer.write_text(
        "version https://git-lfs.github.com/spec/v1\n"
        "oid sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef\n"
        "size 123456789\n",
        encoding="utf-8",
        newline="\n",
    )
    _git(repo, "add", "model.onnx")
    _git(repo, "commit", "-m", "lfs pointer")

    assert repository_snapshot_error(repo) == "git_lfs_pointer_present"
    assert repository_snapshot_error(repo, allow_lfs_pointers=True) is None


def test_snapshot_validator_separates_static_symlink_policy_from_execution(tmp_path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init")
    # A tracked symlink materialized as a plain file, as Git for Windows checks it out.
    _git(repo, "config", "core.symlinks", "false")
    _git(repo, "config", "user.email", "test@example.invalid")
    _git(repo, "config", "user.name", "Test User")
    target = repo / "target.txt"
    target.write_text("target\n", encoding="utf-8")
    _git(repo, "add", "target.txt")
    _git(repo, "commit", "-m", "target")
    blob = subprocess.run(
        ["git", "-C", str(repo), "hash-object", "-w", "--stdin"],
        input="target.txt",
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    _git(repo, "update-index", "--add", "--cacheinfo", f"120000,{blob},link.txt")
    _git(repo, "commit", "-m", "symlink")
    (repo / "link.txt").write_text("target.txt", encoding="utf-8")

    assert _git_output(repo, "status", "--porcelain=v1") == ""
    assert repository_snapshot_error(repo) == "tracked_symlink_present"
    assert repository_snapshot_error(repo, allow_symlinks=True) is None


def test_snapshot_validator_can_accept_unmaterialized_gitlink_for_static_only(
    tmp_path,
) -> None:
    child = tmp_path / "child"
    child.mkdir()
    _git(child, "init")
    _git(child, "config", "user.email", "test@example.invalid")
    _git(child, "config", "user.name", "Test User")
    (child / "child.txt").write_text("child\n", encoding="utf-8")
    _git(child, "add", "child.txt")
    _git(child, "commit", "-m", "child")

    parent = tmp_path / "parent"
    parent.mkdir()
    _git(parent, "init")
    _git(parent, "config", "user.email", "test@example.invalid")
    _git(parent, "config", "user.name", "Test User")
    child_commit = _git_output(child, "rev-parse", "HEAD")
    _git(
        parent,
        "update-index",
        "--add",
        "--cacheinfo",
        f"160000,{child_commit},vendor/child",
    )
    _git(parent, "commit", "-m", "parent")
    projection = tmp_path / "projection"
    subprocess.run(
        ["git", "clone", "--no-recurse-submodules", str(parent), str(projection)],
        check=True,
        capture_output=True,
        text=True,
    )

    assert repository_snapshot_error(projection) == "gitlink_submodule_present"
    assert (
        repository_snapshot_error(
            projection,
            allow_gitlinks=True,
            allow_unmaterialized_gitlinks=True,
        )
        is None
    )


def test_materializer_uses_fallback_after_primary_projection_failure(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    record = PredictionRecord(
        id="real-labeled-001",
        source="Devpost",
        project="Example",
        event="Event",
        award_status="none",
        project_url="https://example.com/project",
        repo_url="https://github.com/example/project",
        dependency_clues="example-sdk",
        claim=Claim(
            id="real-labeled-001-c0",
            type=ClaimType.SDK,
            dependency="example-sdk",
            text="example-sdk",
        ),
    )
    pin = "1" * 40
    pins = tmp_path / "pins.jsonl"
    pins.write_text(
        json.dumps(
            {
                "schema_version": "repo-pin-v1",
                "submission_id": record.id,
                "repo_url": record.repo_url,
                "commit_sha": pin,
                "commit_timestamp": "2025-01-01T00:00:00Z",
                "submission_deadline": "2025-01-02T00:00:00Z",
                "deadline_source": "https://example.com/deadline",
                "commit_history_source": "https://example.com/history",
                "selection_rule": "latest commit at or before verified deadline",
                "verified_submission_time": True,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    calls: list[tuple[Path, str, Path | None]] = []

    def fake_materialize(
        submission_id: str,
        index: int,
        spec: RepoSpec,
        target: Path,
        commit_sha: str,
        timeout_seconds: int,
        *,
        snapshot_policy: str = "execution",
        reference_repo: Path | None = None,
    ) -> repos_module.RepoMaterialization:
        del commit_sha, timeout_seconds
        calls.append((target, snapshot_policy, reference_repo))
        if len(calls) == 1:
            return repos_module.RepoMaterialization(
                submission_id=submission_id,
                repo_index=index,
                canonical_url=spec.canonical_url,
                status="unavailable",
                error="host projection conflict",
            )
        return repos_module.RepoMaterialization(
            submission_id=submission_id,
            repo_index=index,
            canonical_url=spec.canonical_url,
            local_path=str(target),
            status="available",
        )

    monkeypatch.setattr(repos_module, "_materialize_pinned_repo", fake_materialize)
    cache = tmp_path / "cache"
    fallback = tmp_path / "case-sensitive-fallback"

    rows = materialize_pinned_repos_for_records(
        [record],
        cache,
        repo_pins_path=pins,
        fallback_cache_dir=fallback,
        workers=1,
        snapshot_policy="static",
    )

    assert rows[0].status == "available"
    assert calls == [
        (cache / record.id / "0", "static", None),
        (
            fallback / record.id / "0",
            "static",
            cache / record.id / "0",
        ),
    ]
