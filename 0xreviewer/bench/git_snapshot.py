"""Canonical read-only access to a pinned Git tree without host-path projection loss."""

from __future__ import annotations

import os
from pathlib import Path, PurePosixPath
import subprocess
from typing import Collection


class GitSnapshotError(ValueError):
    """The pinned Git object snapshot could not be read completely."""


def git_object_snapshot_error(repo_path: str | Path) -> str | None:
    """Return an error unless every root-tree blob is present in the local object store."""

    root = Path(repo_path)
    try:
        entries = _tree_entries(root)
        blobs = tuple(
            dict.fromkeys(oid for mode, kind, oid, _size, _path in entries if kind == "blob")
        )
        checked = _batch_check(root, blobs)
        if set(checked) != set(blobs):
            return "git_root_blob_missing"
        if any(kind != "blob" for kind, _size in checked.values()):
            return "git_root_object_type_mismatch"
    except (OSError, subprocess.TimeoutExpired, UnicodeError, GitSnapshotError):
        return "git_object_snapshot_inspection_failed"
    return None


def git_snapshot_texts(
    repo_path: str | Path,
    *,
    suffixes: Collection[str],
    skip_dirs: Collection[str],
    skip_names: Collection[str] = (),
    max_blob_bytes: int = 2 * 1024 * 1024,
) -> dict[str, str]:
    """Read selected text blobs from ``HEAD`` by OID, preserving logical Git paths."""

    root = Path(repo_path)
    selected: list[tuple[str, str]] = []
    normalized_suffixes = {value.casefold() for value in suffixes}
    normalized_skip_dirs = {value.casefold() for value in skip_dirs}
    normalized_skip_names = {value.casefold() for value in skip_names}
    for mode, kind, oid, size, raw_path in _tree_entries(root):
        if kind != "blob" or mode == "120000" or size is None or size > max_blob_bytes:
            continue
        path = PurePosixPath(raw_path)
        if {part.casefold() for part in path.parts} & normalized_skip_dirs:
            continue
        if path.name.casefold() in normalized_skip_names:
            continue
        if path.suffix.casefold() not in normalized_suffixes:
            continue
        selected.append((raw_path, oid))
    contents = _batch_contents(root, tuple(dict.fromkeys(oid for _path, oid in selected)))
    texts: dict[str, str] = {}
    for raw_path, oid in selected:
        raw = contents.get(oid)
        if raw is None:
            raise GitSnapshotError(f"missing selected blob {oid}")
        text = raw.decode("utf-8", errors="replace")
        if "\x00" not in text:
            texts[raw_path] = text
    return texts


def _tree_entries(root: Path) -> tuple[tuple[str, str, str, int | None, str], ...]:
    completed = subprocess.run(
        _git_command(root, "ls-tree", "-rlz", "--full-tree", "HEAD"),
        check=False,
        capture_output=True,
        timeout=60,
        env=_git_environment(),
    )
    if completed.returncode != 0:
        raise GitSnapshotError("git ls-tree failed")
    entries: list[tuple[str, str, str, int | None, str]] = []
    for raw in completed.stdout.split(b"\0"):
        if not raw:
            continue
        header, separator, encoded_path = raw.partition(b"\t")
        fields = header.split()
        if not separator or len(fields) != 4:
            raise GitSnapshotError("git ls-tree returned an unreadable entry")
        mode, kind, oid, raw_size = (field.decode("ascii") for field in fields)
        size = None if raw_size == "-" else int(raw_size)
        path = encoded_path.decode("utf-8", errors="surrogateescape")
        entries.append((mode, kind, oid, size, path))
    return tuple(entries)


def _batch_check(root: Path, oids: tuple[str, ...]) -> dict[str, tuple[str, int]]:
    if not oids:
        return {}
    completed = subprocess.run(
        _git_command(root, "cat-file", "--batch-check"),
        input=("\n".join(oids) + "\n").encode("ascii"),
        check=False,
        capture_output=True,
        timeout=120,
        env=_git_environment(),
    )
    if completed.returncode != 0:
        raise GitSnapshotError("git cat-file --batch-check failed")
    out: dict[str, tuple[str, int]] = {}
    for line in completed.stdout.decode("ascii", errors="replace").splitlines():
        fields = line.split()
        if len(fields) == 2 and fields[1] in {"missing", "filtered"}:
            continue
        if len(fields) != 3:
            raise GitSnapshotError("git cat-file --batch-check returned an unreadable row")
        oid, kind, raw_size = fields
        out[oid] = (kind, int(raw_size))
    return out


def _batch_contents(root: Path, oids: tuple[str, ...]) -> dict[str, bytes]:
    if not oids:
        return {}
    completed = subprocess.run(
        _git_command(root, "cat-file", "--batch"),
        input=("\n".join(oids) + "\n").encode("ascii"),
        check=False,
        capture_output=True,
        timeout=180,
        env=_git_environment(),
    )
    if completed.returncode != 0:
        raise GitSnapshotError("git cat-file --batch failed")
    raw = completed.stdout
    cursor = 0
    out: dict[str, bytes] = {}
    for expected_oid in oids:
        end = raw.find(b"\n", cursor)
        if end < 0:
            raise GitSnapshotError("git cat-file --batch omitted an object header")
        fields = raw[cursor:end].decode("ascii", errors="replace").split()
        if len(fields) != 3 or fields[0] != expected_oid or fields[1] != "blob":
            raise GitSnapshotError("git cat-file --batch returned an invalid object header")
        size = int(fields[2])
        start = end + 1
        finish = start + size
        if finish >= len(raw) or raw[finish : finish + 1] != b"\n":
            raise GitSnapshotError("git cat-file --batch returned truncated object content")
        out[expected_oid] = raw[start:finish]
        cursor = finish + 1
    if raw[cursor:]:
        raise GitSnapshotError("git cat-file --batch returned unexpected trailing output")
    return out


def _git_command(root: Path, *args: str) -> tuple[str, ...]:
    resolved = root.resolve()
    return ("git", "-c", f"safe.directory={resolved}", "-C", str(resolved), *args)


def _git_environment() -> dict[str, str]:
    environment = os.environ.copy()
    environment["GIT_NO_LAZY_FETCH"] = "1"
    environment["GIT_LFS_SKIP_SMUDGE"] = "1"
    return environment
