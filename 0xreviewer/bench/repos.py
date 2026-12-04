"""GitHub repository URL normalization and optional local materialization."""

from __future__ import annotations

import os
import re
import subprocess
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal, Protocol
from urllib.parse import unquote, urlparse

from pydantic import BaseModel, ConfigDict

RepoStatus = Literal["available", "unavailable", "not_requested"]
SnapshotPolicy = Literal["static", "execution"]


class RepositoryRecord(Protocol):
    """Minimal label-free record shape required for repository materialization."""

    id: str
    repo_url: str


class RepoSpec(BaseModel):
    """A canonical GitHub repository plus optional path/ref from the source URL."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    original_url: str
    canonical_url: str
    owner: str
    repo: str
    kind: str | None = None
    ref: str | None = None
    subpath: str | None = None


class RepoMaterialization(BaseModel):
    """Result of resolving one repo URL for a submission."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    submission_id: str
    repo_index: int
    canonical_url: str | None = None
    local_path: str | None = None
    status: RepoStatus
    error: str | None = None


def github_repo_specs(raw: str) -> tuple[RepoSpec, ...]:
    """Extract canonical GitHub repositories from a markdown cell.

    Supports plain repo URLs, ``tree/<ref>/...`` URLs, ``blob/<ref>/...`` URLs, trailing
    slashes, and semicolon-separated multiple repositories.
    """
    specs: list[RepoSpec] = []
    seen: set[tuple[str, str | None, str | None]] = set()
    for part in [p.strip() for p in re.split(r"\s*;\s*", raw or "") if p.strip()]:
        spec = _github_repo_spec(part)
        if spec is None:
            continue
        key = (spec.canonical_url, spec.ref, spec.subpath)
        if key in seen:
            continue
        specs.append(spec)
        seen.add(key)
    return tuple(specs)


def materialize_repos_for_records(
    records: Iterable[RepositoryRecord],
    cache_dir: str | Path,
    *,
    clone: bool = True,
    timeout_seconds: int = 120,
) -> tuple[RepoMaterialization, ...]:
    """Clone or resolve all GitHub repos for ``records`` under ``cache_dir``.

    Clone failures are recorded per repo and never raise; the experiment can still emit
    INC/coverage-miss rows for unavailable repositories.
    """
    cache = Path(cache_dir)
    results: list[RepoMaterialization] = []
    for record in records:
        specs = github_repo_specs(record.repo_url)
        if not specs:
            results.append(
                RepoMaterialization(
                    submission_id=record.id,
                    repo_index=0,
                    status="unavailable",
                    error="no canonical GitHub repository URL found",
                )
            )
            continue
        for index, spec in enumerate(specs):
            target = cache / record.id / str(index)
            results.append(
                _materialize_repo(record.id, index, spec, target, clone, timeout_seconds)
            )
    return tuple(results)


def materialize_pinned_repos_for_records(
    records: Iterable[RepositoryRecord],
    cache_dir: str | Path,
    *,
    repo_pins_path: str | Path,
    fallback_cache_dir: str | Path | None = None,
    unavailable_submission_ids: set[str] | None = None,
    workers: int = 8,
    timeout_seconds: int = 300,
    snapshot_policy: SnapshotPolicy = "execution",
) -> tuple[RepoMaterialization, ...]:
    """Materialize exact verified commits without substituting current repository HEAD.

    Every source repository must have a matching submission-time pin. Projects frozen as
    repository-unavailable remain represented by explicit unavailable rows and are never cloned.
    Existing cache directories are accepted only when they can be checked out to the same pin.
    """

    from .repo_pins import load_repo_pins, normalized_github_url

    cache = Path(cache_dir)
    fallback_cache = Path(fallback_cache_dir) if fallback_cache_dir is not None else None
    unavailable = unavailable_submission_ids or set()
    pins = {
        (pin.submission_id, normalized_github_url(str(pin.repo_url))): pin
        for pin in load_repo_pins(repo_pins_path)
    }
    tasks: list[tuple[str, int, RepoSpec, Path, Path | None, str]] = []
    results: list[RepoMaterialization] = []
    for record in records:
        specs = github_repo_specs(record.repo_url)
        if record.id in unavailable:
            for index, spec in enumerate(specs or (None,)):
                results.append(
                    RepoMaterialization(
                        submission_id=record.id,
                        repo_index=index,
                        canonical_url=spec.canonical_url if spec is not None else None,
                        status="unavailable",
                        error="no verified submission-time repository snapshot",
                    )
                )
            continue
        if not specs:
            results.append(
                RepoMaterialization(
                    submission_id=record.id,
                    repo_index=0,
                    status="unavailable",
                    error="no canonical GitHub repository URL found",
                )
            )
            continue
        for index, spec in enumerate(specs):
            pin = pins.get((record.id, normalized_github_url(spec.canonical_url)))
            if pin is None:
                results.append(
                    RepoMaterialization(
                        submission_id=record.id,
                        repo_index=index,
                        canonical_url=spec.canonical_url,
                        status="unavailable",
                        error="matching verified submission-time pin is unavailable",
                    )
                )
                continue
            target = cache / record.id / str(index)
            fallback_target = (
                fallback_cache / record.id / str(index) if fallback_cache is not None else None
            )
            tasks.append((record.id, index, spec, target, fallback_target, pin.commit_sha))

    def materialize(
        task: tuple[str, int, RepoSpec, Path, Path | None, str],
    ) -> RepoMaterialization:
        submission_id, index, spec, target, fallback_target, commit_sha = task
        primary = _materialize_pinned_repo(
            submission_id,
            index,
            spec,
            target,
            commit_sha,
            timeout_seconds,
            snapshot_policy=snapshot_policy,
        )
        if primary.status == "available" or fallback_target is None:
            return primary
        return _materialize_pinned_repo(
            submission_id,
            index,
            spec,
            fallback_target,
            commit_sha,
            timeout_seconds,
            snapshot_policy=snapshot_policy,
            reference_repo=target,
        )

    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        results.extend(executor.map(materialize, tasks))
    return tuple(sorted(results, key=lambda item: (item.submission_id, item.repo_index)))


def first_available_repo_paths(
    materializations: Iterable[RepoMaterialization],
) -> dict[str, str]:
    """Return the first available local path for each submission."""
    out: dict[str, str] = {}
    for item in materializations:
        if item.status == "available" and item.local_path and item.submission_id not in out:
            out[item.submission_id] = item.local_path
    return out


def repo_status_by_submission(
    materializations: Iterable[RepoMaterialization],
) -> dict[str, RepoStatus]:
    """Collapse per-repo status to one status per submission."""
    grouped: dict[str, list[RepoStatus]] = {}
    for item in materializations:
        grouped.setdefault(item.submission_id, []).append(item.status)
    out: dict[str, RepoStatus] = {}
    for submission_id, statuses in grouped.items():
        if "available" in statuses:
            out[submission_id] = "available"
        elif "not_requested" in statuses:
            out[submission_id] = "not_requested"
        else:
            out[submission_id] = "unavailable"
    return out


def _github_repo_spec(raw: str) -> RepoSpec | None:
    url = raw
    if url.startswith("github.com/"):
        url = f"https://{url}"
    parsed = urlparse(url)
    if parsed.netloc.lower() not in {"github.com", "www.github.com"}:
        return None
    parts = [unquote(part) for part in parsed.path.strip("/").split("/") if part]
    if len(parts) < 2 or parts[0] == "orgs":
        return None
    owner = parts[0]
    repo = parts[1]
    if repo.endswith(".git"):
        repo = repo[:-4]
    if not owner or not repo:
        return None

    kind = ref = subpath = None
    if len(parts) >= 4 and parts[2] in {"tree", "blob"}:
        kind = parts[2]
        ref = parts[3]
        subpath = "/".join(parts[4:]) or None

    return RepoSpec(
        original_url=raw,
        canonical_url=f"https://github.com/{owner}/{repo}",
        owner=owner,
        repo=repo,
        kind=kind,
        ref=ref,
        subpath=subpath,
    )


def _materialize_repo(
    submission_id: str,
    index: int,
    spec: RepoSpec,
    target: Path,
    clone: bool,
    timeout_seconds: int,
) -> RepoMaterialization:
    if target.is_dir():
        repair_errors = _repair_existing_repository(
            target,
            clone_submodules=clone,
            timeout_seconds=timeout_seconds,
        )
        return RepoMaterialization(
            submission_id=submission_id,
            repo_index=index,
            canonical_url=spec.canonical_url,
            local_path=str(target),
            status="available",
            error="; ".join(repair_errors)[:500] or None,
        )
    if not clone:
        return RepoMaterialization(
            submission_id=submission_id,
            repo_index=index,
            canonical_url=spec.canonical_url,
            status="not_requested",
            error="clone disabled",
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        proc = subprocess.run(
            ["git", "clone", "--depth", "1", spec.canonical_url, str(target)],
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return RepoMaterialization(
            submission_id=submission_id,
            repo_index=index,
            canonical_url=spec.canonical_url,
            status="unavailable",
            error=str(exc),
        )
    if proc.returncode != 0:
        return RepoMaterialization(
            submission_id=submission_id,
            repo_index=index,
            canonical_url=spec.canonical_url,
            status="unavailable",
            error=(proc.stderr or proc.stdout).strip()[:500],
        )
    repair_errors = _repair_existing_repository(
        target,
        clone_submodules=True,
        timeout_seconds=timeout_seconds,
    )
    return RepoMaterialization(
        submission_id=submission_id,
        repo_index=index,
        canonical_url=spec.canonical_url,
        local_path=str(target),
        status="available",
        error="; ".join(repair_errors)[:500] or None,
    )


def _materialize_pinned_repo(
    submission_id: str,
    index: int,
    spec: RepoSpec,
    target: Path,
    commit_sha: str,
    timeout_seconds: int,
    *,
    snapshot_policy: SnapshotPolicy = "execution",
    reference_repo: Path | None = None,
) -> RepoMaterialization:
    if target.exists() and not (target / ".git").exists():
        return RepoMaterialization(
            submission_id=submission_id,
            repo_index=index,
            canonical_url=spec.canonical_url,
            status="unavailable",
            error="pinned cache target exists but is not a Git repository",
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        if not target.exists():
            clone_args = [
                "git",
                "-c",
                "core.autocrlf=false",
                "-c",
                "core.eol=lf",
                "-c",
                "core.longpaths=true",
                "clone",
                "--filter=blob:none",
                "--no-checkout",
            ]
            if reference_repo is not None and (reference_repo / ".git").exists():
                clone_args.extend(("--reference-if-able", str(reference_repo)))
            clone_args.extend((spec.canonical_url, str(target)))
            clone = subprocess.run(
                clone_args,
                check=False,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                env=_git_environment(),
            )
            if clone.returncode != 0:
                return _pinned_failure(
                    submission_id, index, spec, f"clone failed: {_process_error(clone)}"
                )
        origin = _git(
            target,
            ("remote", "get-url", "origin"),
            timeout_seconds=timeout_seconds,
            text=True,
        )
        if origin.returncode != 0 or _repo_identity(origin.stdout) != _repo_identity(
            spec.canonical_url
        ):
            return _pinned_failure(
                submission_id,
                index,
                spec,
                "pinned cache origin does not match the frozen repository URL",
            )
        for key, value in (
            ("core.autocrlf", "false"),
            ("core.eol", "lf"),
            ("core.longpaths", "true"),
        ):
            configured = _git(
                target,
                ("config", key, value),
                timeout_seconds=timeout_seconds,
                text=True,
            )
            if configured.returncode != 0:
                return _pinned_failure(
                    submission_id,
                    index,
                    spec,
                    f"pin checkout configuration failed: {_process_error(configured)}",
                )
        current = _git(
            target,
            ("rev-parse", "HEAD"),
            timeout_seconds=timeout_seconds,
            text=True,
        )
        head = current.stdout.strip() if current.returncode == 0 else ""
        pinned_commit = _git(
            target,
            ("cat-file", "-e", f"{commit_sha}^{{commit}}"),
            timeout_seconds=timeout_seconds,
            text=True,
        )
        if head != commit_sha and pinned_commit.returncode != 0:
            fetch = _git(
                target,
                ("fetch", "--depth", "1", "origin", commit_sha),
                timeout_seconds=timeout_seconds,
                text=True,
            )
            if fetch.returncode != 0:
                return _pinned_failure(
                    submission_id, index, spec, f"pin fetch failed: {_process_error(fetch)}"
                )
        # ``git clone --no-checkout`` still resolves HEAD.  When the requested pin is that
        # same commit, comparing only commit IDs would leave an empty worktree.  Always perform
        # the checkout, but do not force-overwrite genuine local modifications in a reused cache.
        checkout = _git(
            target,
            ("checkout", "--detach", commit_sha),
            timeout_seconds=timeout_seconds,
            text=True,
        )
        if checkout.returncode != 0:
            return _pinned_failure(
                submission_id,
                index,
                spec,
                f"pin checkout failed: {_process_error(checkout)}",
            )
        submodule_errors = (
            _materialize_pinned_submodules(target, timeout_seconds=timeout_seconds)
            if snapshot_policy == "execution"
            else []
        )
        verified = _git(
            target,
            ("rev-parse", "HEAD"),
            timeout_seconds=timeout_seconds,
            text=True,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return _pinned_failure(submission_id, index, spec, str(exc))
    actual = verified.stdout.strip() if verified.returncode == 0 else ""
    if actual != commit_sha:
        return _pinned_failure(
            submission_id,
            index,
            spec,
            f"pinned HEAD mismatch: expected {commit_sha}, got {actual or 'unknown'}",
        )
    from .git_snapshot import git_object_snapshot_error
    from .repo_pins import repository_snapshot_error

    snapshot_error = repository_snapshot_error(
        target,
        allow_gitlinks=snapshot_policy == "static",
        allow_unmaterialized_gitlinks=snapshot_policy == "static",
        allow_symlinks=snapshot_policy == "static",
        allow_lfs_pointers=snapshot_policy == "static",
        verify_worktree_blob_hashes=snapshot_policy == "execution",
    )
    if snapshot_error is not None:
        return _pinned_failure(
            submission_id,
            index,
            spec,
            f"pinned snapshot validation failed: {snapshot_error}",
        )
    if snapshot_policy == "static":
        object_error = git_object_snapshot_error(target)
        if object_error is not None:
            return _pinned_failure(
                submission_id,
                index,
                spec,
                f"pinned object snapshot validation failed: {object_error}",
            )
    return RepoMaterialization(
        submission_id=submission_id,
        repo_index=index,
        canonical_url=spec.canonical_url,
        local_path=str(target),
        status="available",
        error="; ".join(submodule_errors)[:500] or None,
    )


def _pinned_failure(
    submission_id: str,
    index: int,
    spec: RepoSpec,
    error: str,
) -> RepoMaterialization:
    return RepoMaterialization(
        submission_id=submission_id,
        repo_index=index,
        canonical_url=spec.canonical_url,
        status="unavailable",
        error=error[:500],
    )


def _repair_existing_repository(
    target: Path,
    *,
    clone_submodules: bool,
    timeout_seconds: int,
) -> list[str]:
    """Recover missing tracked files and pinned submodules in a cached Git repository."""
    errors: list[str] = []
    if not (target / ".git").exists():
        return errors
    errors.extend(_restore_missing_tracked_files(target, timeout_seconds=timeout_seconds))
    if clone_submodules:
        errors.extend(_materialize_pinned_submodules(target, timeout_seconds=timeout_seconds))
    return errors


def _restore_missing_tracked_files(target: Path, *, timeout_seconds: int) -> list[str]:
    proc = _git(
        target,
        ("ls-tree", "-r", "-z", "HEAD"),
        timeout_seconds=timeout_seconds,
        text=False,
    )
    if proc.returncode != 0:
        return [f"git tree inventory failed: {_process_error(proc)}"]
    errors: list[str] = []
    for entry in proc.stdout.split(b"\x00"):
        if not entry or b"\t" not in entry:
            continue
        metadata, raw_rel = entry.split(b"\t", 1)
        fields = metadata.split()
        if len(fields) != 3 or fields[1] != b"blob":
            continue
        rel = raw_rel.decode("utf-8", errors="surrogateescape").replace("\\", "/")
        destination = target.joinpath(*rel.split("/"))
        if destination.is_file() or not _windows_safe_relative_path(rel):
            continue
        blob = _git(
            target,
            ("show", fields[2].decode("ascii")),
            timeout_seconds=timeout_seconds,
            text=False,
        )
        if blob.returncode != 0:
            errors.append(f"could not restore {rel}: {_process_error(blob)}")
            continue
        try:
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(blob.stdout)
        except OSError as exc:
            errors.append(f"could not restore {rel}: {exc}")
    return errors


def _materialize_pinned_submodules(target: Path, *, timeout_seconds: int) -> list[str]:
    modules_path = target / ".gitmodules"
    modules = (
        _parse_gitmodules(modules_path.read_text(encoding="utf-8", errors="replace"))
        if modules_path.is_file()
        else {}
    )
    tree = _git(
        target,
        ("ls-tree", "-r", "-z", "HEAD"),
        timeout_seconds=timeout_seconds,
        text=False,
    )
    if tree.returncode != 0:
        return [f"submodule inventory failed: {_process_error(tree)}"]
    gitlinks: dict[str, str] = {}
    for entry in tree.stdout.split(b"\x00"):
        if not entry or b"\t" not in entry:
            continue
        metadata, raw_rel = entry.split(b"\t", 1)
        fields = metadata.split()
        if len(fields) == 3 and fields[0] == b"160000" and fields[1] == b"commit":
            gitlinks[raw_rel.decode("utf-8", errors="replace")] = fields[2].decode("ascii")
    errors: list[str] = []
    for rel, commit in sorted(gitlinks.items()):
        url = modules.get(rel)
        child = target.joinpath(*rel.split("/"))
        if not url:
            errors.append(f"submodule {rel} has no URL")
            continue
        if not (child / ".git").exists():
            if child.exists() and any(child.iterdir()):
                errors.append(f"submodule path is non-empty and not a Git repository: {rel}")
                continue
            if child.exists():
                child.rmdir()
            clone = subprocess.run(
                ["git", "clone", "--filter=blob:none", "--no-checkout", url, str(child)],
                check=False,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                env=_git_environment(),
            )
            if clone.returncode != 0:
                errors.append(f"submodule clone failed for {rel}: {_process_error(clone)}")
                if child.is_dir() and not any(child.iterdir()):
                    child.rmdir()
                continue
        checkout = _git(
            child,
            ("checkout", "--detach", commit),
            timeout_seconds=timeout_seconds,
            text=True,
        )
        if checkout.returncode != 0:
            fetch = _git(
                child,
                ("fetch", "--depth", "1", "origin", commit),
                timeout_seconds=timeout_seconds,
                text=True,
            )
            if fetch.returncode == 0:
                checkout = _git(
                    child,
                    ("checkout", "--detach", commit),
                    timeout_seconds=timeout_seconds,
                    text=True,
                )
            if checkout.returncode != 0:
                errors.append(f"submodule checkout failed for {rel}: {_process_error(checkout)}")
                continue
        errors.extend(
            f"{rel}: {error}"
            for error in _repair_existing_repository(
                child,
                clone_submodules=True,
                timeout_seconds=timeout_seconds,
            )
        )
    return errors


def _parse_gitmodules(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    current_path: str | None = None
    current_url: str | None = None
    for raw_line in [*text.splitlines(), "[end]"]:
        line = raw_line.strip()
        if line.startswith("["):
            if current_path and current_url:
                out[current_path] = current_url
            current_path = None
            current_url = None
        elif "=" in line:
            key, value = (part.strip() for part in line.split("=", 1))
            if key == "path":
                current_path = value.replace("\\", "/")
            elif key == "url":
                current_url = value
    return out


def _windows_safe_relative_path(rel: str) -> bool:
    if not rel or rel.startswith("/") or ".." in Path(rel).parts:
        return False
    return all(not re.search(r'[<>:"|?*]', part) for part in rel.split("/"))


def _repo_identity(value: str) -> str:
    normalized = value.strip().replace("\\", "/").rstrip("/")
    if normalized.lower().endswith(".git"):
        normalized = normalized[:-4]
    return normalized.casefold()


def _git(
    target: Path,
    args: tuple[str, ...],
    *,
    timeout_seconds: int,
    text: bool,
) -> subprocess.CompletedProcess:
    safe = target.resolve().as_posix()
    return subprocess.run(
        ["git", "-c", f"safe.directory={safe}", "-C", str(target), *args],
        check=False,
        capture_output=True,
        text=text,
        timeout=timeout_seconds,
        env=_git_environment(),
    )


def _git_environment() -> dict[str, str]:
    """Disable implicit Git-LFS downloads while inspecting frozen source snapshots."""

    environment = os.environ.copy()
    environment["GIT_LFS_SKIP_SMUDGE"] = "1"
    return environment


def _process_error(proc: subprocess.CompletedProcess) -> str:
    raw = proc.stderr or proc.stdout
    if isinstance(raw, bytes):
        return raw.decode("utf-8", errors="replace").strip()[:300]
    return str(raw).strip()[:300]
