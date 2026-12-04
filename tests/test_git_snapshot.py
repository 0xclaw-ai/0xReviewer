"""Canonical Git object snapshots are independent of Windows path projection."""

from __future__ import annotations

from importlib import import_module
from pathlib import Path
import subprocess

_git_snapshot = import_module("0xreviewer.bench.git_snapshot")

git_object_snapshot_error = _git_snapshot.git_object_snapshot_error
git_snapshot_texts = _git_snapshot.git_snapshot_texts


def _git(root: Path, *args: str, input_text: str | None = None) -> str:
    return subprocess.run(
        ["git", "-C", str(root), *args],
        input=input_text,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _blob(root: Path, content: str) -> str:
    return (
        subprocess.run(
            ["git", "-C", str(root), "hash-object", "-w", "--stdin"],
            input=content.encode("utf-8"),
            check=True,
            capture_output=True,
        )
        .stdout.decode("ascii")
        .strip()
    )


def _repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init")
    _git(repo, "config", "user.email", "test@example.invalid")
    _git(repo, "config", "user.name", "Test User")
    _git(repo, "config", "core.ignorecase", "false")
    return repo


def test_git_snapshot_preserves_case_colliding_logical_paths(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    upper = _blob(repo, "UPPER = True\n")
    lower = _blob(repo, "lower = True\n")
    _git(repo, "update-index", "--add", "--cacheinfo", f"100644,{upper},src/Case.py")
    _git(repo, "update-index", "--add", "--cacheinfo", f"100644,{lower},src/case.py")
    _git(repo, "commit", "-m", "case collision")

    texts = git_snapshot_texts(repo, suffixes={".py"}, skip_dirs=set())

    assert texts == {
        "src/Case.py": "UPPER = True\n",
        "src/case.py": "lower = True\n",
    }
    assert git_object_snapshot_error(repo) is None


def test_git_snapshot_reads_long_logical_path_without_opening_it(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    oid = _blob(repo, "print('long path')\n")
    logical_path = "/".join(("nested" * 8,) * 7) + "/entry.py"
    assert len(str(repo / Path(logical_path))) > 260
    _git(repo, "update-index", "--add", "--cacheinfo", f"100644,{oid},{logical_path}")
    _git(repo, "commit", "-m", "long path")

    texts = git_snapshot_texts(repo, suffixes={".py"}, skip_dirs=set())

    assert texts[logical_path] == "print('long path')\n"
    assert git_object_snapshot_error(repo) is None


def test_git_snapshot_returns_canonical_blob_not_crlf_projection(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    attributes = repo / ".gitattributes"
    attributes.write_text("*.txt text eol=crlf\n", encoding="utf-8", newline="\n")
    tracked = repo / "fixture.txt"
    tracked.write_text("first\nsecond\n", encoding="utf-8", newline="\n")
    _git(repo, "add", ".gitattributes", "fixture.txt")
    _git(repo, "commit", "-m", "crlf")
    tracked.unlink()
    _git(repo, "checkout", "--", "fixture.txt")
    assert tracked.read_bytes() == b"first\r\nsecond\r\n"

    texts = git_snapshot_texts(repo, suffixes={".txt"}, skip_dirs=set())

    assert texts["fixture.txt"] == "first\nsecond\n"
