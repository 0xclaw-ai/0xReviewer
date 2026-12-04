"""Verified submission-time repository snapshot sidecar."""

from __future__ import annotations

from datetime import datetime
import hashlib
import os
from pathlib import Path
import re
import subprocess

from pydantic import BaseModel, ConfigDict, HttpUrl, model_validator


_FROZEN = ConfigDict(frozen=True, extra="forbid")


class RepoPinRecord(BaseModel):
    model_config = _FROZEN

    schema_version: str = "repo-pin-v1"
    submission_id: str
    repo_url: HttpUrl
    commit_sha: str
    commit_timestamp: datetime
    submission_deadline: datetime
    deadline_source: HttpUrl
    commit_history_source: HttpUrl
    selection_rule: str
    verified_submission_time: bool

    @model_validator(mode="after")
    def _validate_pin(self) -> RepoPinRecord:
        if not re.fullmatch(r"[0-9a-f]{40}", self.commit_sha):
            raise ValueError("repo pin commit must be a full lowercase SHA-1")
        if self.commit_timestamp > self.submission_deadline:
            raise ValueError("repo pin commit occurs after the submission deadline")
        if not self.verified_submission_time:
            raise ValueError("unverified records cannot enter the repo pin manifest")
        if (
            "latest" not in self.selection_rule.lower()
            or "deadline" not in self.selection_rule.lower()
        ):
            raise ValueError("repo pin selection rule must state latest-at-deadline semantics")
        return self


def load_repo_pins(path: str | Path) -> tuple[RepoPinRecord, ...]:
    candidate = Path(path)
    if not candidate.is_file():
        return ()
    rows: list[RepoPinRecord] = []
    seen: set[tuple[str, str]] = set()
    for number, line in enumerate(candidate.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        record = RepoPinRecord.model_validate_json(line)
        key = (record.submission_id, normalized_github_url(str(record.repo_url)))
        if key in seen:
            raise ValueError(
                "duplicate repo pin for "
                f"{record.submission_id} repository {record.repo_url} at line {number}"
            )
        seen.add(key)
        rows.append(record)
    return tuple(rows)


def repo_pin_for(
    path: str | Path,
    submission_id: str,
    repo_url: str | None = None,
) -> RepoPinRecord | None:
    candidates = tuple(item for item in load_repo_pins(path) if item.submission_id == submission_id)
    if repo_url is not None:
        expected = normalized_github_url(repo_url)
        return next(
            (item for item in candidates if normalized_github_url(str(item.repo_url)) == expected),
            None,
        )
    # Keep the v1 single-repository call form working. Multiple repositories require an
    # explicit URL so callers can never silently attach the first pin to the wrong repo.
    return candidates[0] if len(candidates) == 1 else None


def normalized_github_url(value: str) -> str:
    normalized = value.strip().lower().rstrip("/").removesuffix(".git")
    if normalized.startswith("git@github.com:"):
        normalized = "https://github.com/" + normalized.removeprefix("git@github.com:")
    elif normalized.startswith("ssh://git@github.com/"):
        normalized = "https://github.com/" + normalized.removeprefix("ssh://git@github.com/")
    normalized = normalized.replace("https://www.github.com/", "https://github.com/", 1)
    normalized = normalized.replace("http://www.github.com/", "https://github.com/", 1)
    normalized = normalized.replace("http://github.com/", "https://github.com/", 1)
    # Dataset links may pin a submission-time branch while git remotes identify only the
    # repository. Repository identity comparisons must not mistake ``/tree/<branch>`` for a
    # different origin; the branch remains recorded in the original manifest URL and API query.
    match = re.fullmatch(r"(https://github\.com/[^/]+/[^/]+)/(?:tree|blob)/.+", normalized)
    if match is not None:
        normalized = match.group(1)
    return normalized


def repository_snapshot_error(
    repo_path: str | Path,
    *,
    allow_gitlinks: bool = False,
    allow_unmaterialized_gitlinks: bool = False,
    allow_symlinks: bool = False,
    allow_lfs_pointers: bool = False,
    verify_worktree_blob_hashes: bool = True,
) -> str | None:
    """Return why a checkout is not an exact, complete materialization of ``HEAD``.

    The default is the strict execution policy. Static source review may explicitly allow exact
    Git submodules, symlink blobs, and LFS pointer blobs; those allowances do not imply that a
    dynamic route has the corresponding runtime payload or filesystem semantics.
    """

    root = Path(repo_path)
    try:
        status = _git_bytes(
            root,
            "status",
            "--porcelain=v1",
            "-z",
            "--untracked-files=all",
            (
                "--ignore-submodules=all"
                if allow_unmaterialized_gitlinks
                else "--ignore-submodules=none"
            ),
        )
        if status:
            return "working_tree_dirty_or_untracked"

        ignored = _git_bytes(
            root,
            "ls-files",
            "-z",
            "--others",
            "--ignored",
            "--exclude-standard",
        )
        if ignored:
            return "ignored_worktree_files_present"

        visibility = _git_bytes(root, "ls-files", "-v", "-z")
        for entry in visibility.split(b"\0"):
            if not entry:
                continue
            tag, separator, _path = entry.partition(b" ")
            # Normal tracked entries are ``H``. Lower-case tags expose
            # assume-unchanged; ``S`` exposes skip-worktree. Reject every
            # non-normal index visibility state rather than trusting status.
            if not separator or tag != b"H":
                return "git_index_visibility_flags_present"

        sparse = subprocess.run(
            _git_command(root, "config", "--bool", "core.sparseCheckout"),
            check=False,
            capture_output=True,
            timeout=5,
        )
        if sparse.returncode not in {0, 1}:
            return "sparse_checkout_state_unreadable"
        if sparse.stdout.strip().lower() == b"true":
            return "sparse_checkout_enabled"

        index_vs_head = subprocess.run(
            _git_command(root, "diff-index", "--cached", "--quiet", "HEAD", "--"),
            check=False,
            capture_output=True,
            timeout=5,
        )
        if index_vs_head.returncode == 1:
            return "git_index_differs_from_head"
        if index_vs_head.returncode != 0:
            return "git_index_state_unreadable"

        index_entries = _git_bytes(root, "ls-files", "-s", "-z")
        tracked_files: list[tuple[bytes, str, bool]] = []
        gitlinks: list[tuple[bytes, str]] = []
        for entry in index_entries.split(b"\0"):
            if not entry:
                continue
            header, separator, encoded_path = entry.partition(b"\t")
            fields = header.split()
            if not separator or len(fields) != 3 or fields[2] != b"0":
                return "git_index_entry_unreadable"
            mode, blob_id = fields[:2]
            if mode == b"160000":
                if not allow_gitlinks:
                    return "gitlink_submodule_present"
                gitlinks.append((encoded_path, blob_id.decode("ascii")))
                continue
            if mode == b"120000":
                if not allow_symlinks:
                    return "tracked_symlink_present"
                tracked_files.append((encoded_path, blob_id.decode("ascii"), True))
                continue
            if mode in {b"100644", b"100755"}:
                tracked_files.append((encoded_path, blob_id.decode("ascii"), False))

        for encoded_path, expected_commit in gitlinks:
            child = root / os.fsdecode(encoded_path)
            if not child.is_dir() or not (child / ".git").exists():
                if allow_unmaterialized_gitlinks:
                    continue
                return "gitlink_submodule_unmaterialized"
            child_head = _git_bytes(child, "rev-parse", "HEAD").decode("ascii").strip()
            if child_head != expected_commit:
                return "gitlink_submodule_head_mismatch"
            if not verify_worktree_blob_hashes:
                continue
            child_error = repository_snapshot_error(
                child,
                allow_gitlinks=allow_gitlinks,
                allow_unmaterialized_gitlinks=allow_unmaterialized_gitlinks,
                allow_symlinks=allow_symlinks,
                allow_lfs_pointers=allow_lfs_pointers,
            )
            if child_error is not None:
                return f"gitlink_submodule_invalid:{child_error}"

        if not verify_worktree_blob_hashes:
            return None

        lfs_signature = b"version https://git-lfs.github.com/spec/v1"
        for encoded_path, expected_blob, is_symlink_blob in tracked_files:
            path = root / os.fsdecode(encoded_path)
            if is_symlink_blob:
                if _worktree_blob_sha(path) != expected_blob:
                    return "tracked_symlink_differs_from_index"
                continue
            try:
                with path.open("rb") as handle:
                    prefix = handle.read(len(lfs_signature) + 2)
            except OSError:
                return "tracked_file_unreadable"
            if prefix.startswith(lfs_signature) and not allow_lfs_pointers:
                return "git_lfs_pointer_present"
            if _worktree_blob_sha(path) != expected_blob:
                filtered_blob = _filtered_worktree_blob_sha(root, encoded_path)
                if filtered_blob != expected_blob:
                    return "tracked_file_differs_from_index"
    except (OSError, subprocess.TimeoutExpired, UnicodeError, ValueError):
        return "git_snapshot_inspection_failed"
    return None


def _worktree_blob_sha(path: Path) -> str:
    if path.is_symlink():
        content = os.fsencode(os.readlink(path))
        digest = hashlib.sha1(usedforsecurity=False)
        digest.update(f"blob {len(content)}\0".encode("ascii"))
        digest.update(content)
        return digest.hexdigest()
    size = path.stat().st_size
    digest = hashlib.sha1(usedforsecurity=False)
    digest.update(f"blob {size}\0".encode("ascii"))
    read = 0
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            read += len(chunk)
            digest.update(chunk)
    if read != size:
        raise ValueError("tracked file changed while its blob hash was computed")
    return digest.hexdigest()


def _filtered_worktree_blob_sha(root: Path, encoded_path: bytes) -> str:
    relative = os.fsdecode(encoded_path)
    completed = subprocess.run(
        _git_command(root, "hash-object", f"--path={relative}", "--", relative),
        check=False,
        capture_output=True,
        timeout=30,
    )
    if completed.returncode != 0:
        raise ValueError(f"git hash-object failed for {relative}")
    value = completed.stdout.decode("ascii").strip()
    if not re.fullmatch(r"[0-9a-f]{40}", value):
        raise ValueError(f"git hash-object returned an invalid object ID for {relative}")
    return value


def _git_bytes(root: Path, *args: str) -> bytes:
    completed = subprocess.run(
        _git_command(root, *args),
        check=False,
        capture_output=True,
        timeout=5,
    )
    if completed.returncode != 0:
        raise ValueError(f"git {' '.join(args)} failed for cached repository")
    return completed.stdout


def _git_command(root: Path, *args: str) -> tuple[str, ...]:
    """Use a per-invocation ownership exception for read-only snapshot inspection.

    Desktop sandbox and approved network commands can run under different Windows identities.
    A global ``safe.directory`` mutation would be overly broad, so every Git read is scoped to
    the already selected absolute repository root.
    """

    resolved = root.resolve()
    return ("git", "-c", f"safe.directory={resolved}", "-C", str(resolved), *args)
