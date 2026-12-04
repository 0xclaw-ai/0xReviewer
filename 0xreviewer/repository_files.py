"""Deterministic, fail-soft traversal of repository files.

Repository scanners must prune generated/dependency directories before descending into them.
Filtering paths only after ``Path.rglob`` has traversed the tree is too late on Windows, where a
dependency subtree can contain paths that the host cannot represent.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import AbstractSet


def repository_files(
    root: str | Path,
    *,
    skip_dirs: AbstractSet[str] = frozenset(),
) -> tuple[Path, ...]:
    """Return readable host file paths in stable order, pruning before descent.

    An inaccessible subtree is incomplete evidence, not a reason to discard every other file in
    the repository. Callers that need to distinguish partial traversal should use a stricter
    materialization audit before invoking this helper; prediction-time scanners deliberately
    continue over the remaining tree.
    """

    base = Path(root)
    if not base.is_dir():
        return ()
    skipped = {name.casefold() for name in skip_dirs}
    found: list[Path] = []

    def ignore_unrepresentable_subtree(_error: OSError) -> None:
        return None

    for current, dirnames, filenames in os.walk(
        base,
        topdown=True,
        onerror=ignore_unrepresentable_subtree,
        followlinks=False,
    ):
        dirnames[:] = sorted(
            (name for name in dirnames if name.casefold() not in skipped),
            key=str.casefold,
        )
        current_path = Path(current)
        for name in sorted(filenames, key=str.casefold):
            candidate = current_path / name
            try:
                if candidate.is_file():
                    found.append(candidate)
            except OSError:
                continue
    return tuple(sorted(found, key=lambda path: path.relative_to(base).as_posix()))
