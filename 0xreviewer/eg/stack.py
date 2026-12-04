"""Repository stack detection for stack-aware EG routing.

This module is deliberately deterministic and dependency-light: it looks only at repository
file names, extensions, and common manifest files. It does not inspect model output and does
not execute code. The output is a routing hint, not a verdict.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from enum import Enum
import json
from pathlib import Path
from typing import Any

from ..repository_files import repository_files

_SKIP_DIRS = {
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".mypy_cache",
    ".cache",
    ".venv",
    "venv",
    "env",
    "node_modules",
    "bower_components",
    ".next",
    ".nuxt",
    "coverage",
    "build",
    "dist",
    "target",
    "out",
}

_PYTHON_MANIFESTS = {
    "pyproject.toml",
    "requirements.txt",
    "setup.py",
    "setup.cfg",
    "poetry.lock",
    "pipfile",
    "pipfile.lock",
    "environment.yml",
    "environment.yaml",
}
_JS_TS_MANIFESTS = {
    "package.json",
    "pnpm-lock.yaml",
    "yarn.lock",
    "package-lock.json",
    "bun.lockb",
    "next.config.js",
    "next.config.ts",
    "vite.config.js",
    "vite.config.ts",
    "tsconfig.json",
}
_SOLIDITY_MANIFESTS = {
    "foundry.toml",
    "hardhat.config.js",
    "hardhat.config.ts",
    "truffle-config.js",
    "truffle-config.ts",
    "brownie-config.yaml",
}
_RUST_MANIFESTS = {"cargo.toml", "cargo.lock"}
_GO_MANIFESTS = {"go.mod", "go.sum"}
_MOBILE_MANIFESTS = {
    "pubspec.yaml",
    "podfile",
    "gradle.properties",
    "settings.gradle",
    "settings.gradle.kts",
}

_SOURCE_SUFFIX_TO_STACK = {
    ".py": "python",
    ".ipynb": "python",
    ".js": "js_ts",
    ".jsx": "js_ts",
    ".ts": "js_ts",
    ".tsx": "js_ts",
    ".mjs": "js_ts",
    ".cjs": "js_ts",
    ".sol": "solidity",
    ".rs": "rust",
    ".go": "go",
    ".dart": "mobile",
    ".swift": "mobile",
    ".kt": "mobile",
    ".kts": "mobile",
}

STACK_DIAGNOSTIC_PREFIX = "stack_diagnostic="


class RepoStack(str, Enum):
    PYTHON = "python"
    JS_TS = "js_ts"
    SOLIDITY = "solidity"
    RUST = "rust"
    GO = "go"
    MOBILE = "mobile"
    MIXED = "mixed"
    NO_CODE = "no_code"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class StackProfile:
    primary: RepoStack
    stacks: tuple[RepoStack, ...]
    source_counts: dict[str, int]
    manifest_counts: dict[str, int]
    manifests: tuple[str, ...]
    total_files_scanned: int
    reason: str

    def to_diagnostic(self, *, route: str | None = None) -> dict[str, Any]:
        return {
            "manifest_counts": self.manifest_counts,
            "manifests": list(self.manifests[:20]),
            "primary": self.primary.value,
            "reason": self.reason,
            "route": route,
            "source_counts": self.source_counts,
            "stacks": [stack.value for stack in self.stacks],
            "total_files_scanned": self.total_files_scanned,
        }


def detect_stack(repo_path: str | Path | None) -> StackProfile:
    """Detect the likely repository stack from local files."""
    if not repo_path:
        return _profile(RepoStack.UNKNOWN, (), Counter(), Counter(), (), 0, "repo_unavailable")
    repo = Path(repo_path)
    if not repo.is_dir():
        return _profile(RepoStack.UNKNOWN, (), Counter(), Counter(), (), 0, "repo_path_not_found")

    source_counts: Counter[str] = Counter()
    manifest_counts: Counter[str] = Counter()
    manifests: list[str] = []
    total_files = 0
    for path in repository_files(repo, skip_dirs=_SKIP_DIRS):
        if not _analyzable(repo, path):
            continue
        total_files += 1
        rel = path.relative_to(repo).as_posix()
        suffix = path.suffix.lower()
        if stack := _SOURCE_SUFFIX_TO_STACK.get(suffix):
            source_counts[stack] += 1
        if stack := _manifest_stack(path.name.lower()):
            manifest_counts[stack] += 1
            manifests.append(rel)

    stack_names = sorted(set(source_counts) | set(manifest_counts))
    stacks = tuple(RepoStack(name) for name in stack_names)
    if not stacks:
        return _profile(
            RepoStack.NO_CODE,
            (),
            source_counts,
            manifest_counts,
            tuple(manifests),
            total_files,
            "no_supported_code_or_manifest",
        )
    primary = stacks[0] if len(stacks) == 1 else RepoStack.MIXED
    reason = "single_stack" if len(stacks) == 1 else "multiple_stacks"
    return _profile(
        primary,
        stacks,
        source_counts,
        manifest_counts,
        tuple(manifests),
        total_files,
        reason,
    )


def stack_diagnostic_detail(profile: StackProfile, *, route: str) -> str:
    return STACK_DIAGNOSTIC_PREFIX + json.dumps(
        profile.to_diagnostic(route=route),
        ensure_ascii=False,
        sort_keys=True,
    )


def parse_stack_diagnostic_detail(detail: str | None) -> dict[str, Any] | None:
    if not detail or not detail.startswith(STACK_DIAGNOSTIC_PREFIX):
        return None
    parsed = json.loads(detail.removeprefix(STACK_DIAGNOSTIC_PREFIX))
    if not isinstance(parsed, dict):
        return None
    return parsed


def _profile(
    primary: RepoStack,
    stacks: tuple[RepoStack, ...],
    source_counts: Counter[str],
    manifest_counts: Counter[str],
    manifests: tuple[str, ...],
    total_files: int,
    reason: str,
) -> StackProfile:
    return StackProfile(
        primary=primary,
        stacks=stacks,
        source_counts=dict(sorted(source_counts.items())),
        manifest_counts=dict(sorted(manifest_counts.items())),
        manifests=manifests,
        total_files_scanned=total_files,
        reason=reason,
    )


def _manifest_stack(name: str) -> str | None:
    if name in _PYTHON_MANIFESTS:
        return RepoStack.PYTHON.value
    if name in _JS_TS_MANIFESTS:
        return RepoStack.JS_TS.value
    if name in _SOLIDITY_MANIFESTS:
        return RepoStack.SOLIDITY.value
    if name in _RUST_MANIFESTS:
        return RepoStack.RUST.value
    if name in _GO_MANIFESTS:
        return RepoStack.GO.value
    if name in _MOBILE_MANIFESTS:
        return RepoStack.MOBILE.value
    return None


def _analyzable(repo: Path, path: Path) -> bool:
    return not (set(path.relative_to(repo).parts) & _SKIP_DIRS)
