"""Deterministic per-atom repository retrieval for untrusted query refinement."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

from ..bench.git_snapshot import git_snapshot_texts
from .evidence_query import EvidenceQueryAtom
from ..schema import Submission


_TEXT_SUFFIXES = {
    ".c",
    ".cc",
    ".cpp",
    ".cs",
    ".dart",
    ".go",
    ".html",
    ".java",
    ".js",
    ".jsx",
    ".json",
    ".kt",
    ".md",
    ".mjs",
    ".php",
    ".py",
    ".rb",
    ".rs",
    ".sol",
    ".swift",
    ".toml",
    ".ts",
    ".tsx",
    ".vue",
    ".yaml",
    ".yml",
}
_SKIP_DIRS = {
    ".git",
    ".next",
    ".nuxt",
    ".venv",
    "build",
    "dist",
    "node_modules",
    "target",
    "venv",
}
_SKIP_NAMES = {
    "package-lock.json",
    "pnpm-lock.yaml",
    "yarn.lock",
}
_GENERIC_TERMS = {
    "agent",
    "application",
    "backend",
    "claim",
    "code",
    "dependency",
    "frontend",
    "model",
    "service",
    "using",
}
_CODE_SUFFIXES = _TEXT_SUFFIXES - {".md"}
_IMPORT_OR_CALL = re.compile(
    r"\b(?:from|import|require|fetch|new|await|return|class|function|def)\b|\w+\s*\(",
    flags=re.IGNORECASE,
)


@dataclass(frozen=True)
class _Hit:
    score: int
    rel: str
    line: int
    text: str


def build_atom_repository_context(
    submission: Submission,
    atoms: tuple[EvidenceQueryAtom, ...],
    *,
    max_files_per_atom: int = 6,
    max_chars_per_atom: int = 7000,
    max_total_chars: int = 36000,
) -> str:
    """Retrieve bounded, atom-specific snippets from a complete repository text scan."""
    if not submission.repo_path or not atoms:
        return ""
    root = Path(submission.repo_path)
    if not root.is_dir():
        return ""
    files = _read_repository(root)
    sections: list[str] = []
    remaining = max_total_chars
    for atom in atoms:
        section = _atom_section(atom, files, max_files_per_atom=max_files_per_atom)
        section = section[:max_chars_per_atom]
        if not section or remaining <= 0:
            continue
        section = section[:remaining]
        sections.append(section)
        remaining -= len(section)
    return "\n\n".join(sections)


def _read_repository(root: Path) -> dict[str, str]:
    if (root / ".git").exists():
        return git_snapshot_texts(
            root,
            suffixes=_TEXT_SUFFIXES,
            skip_dirs=_SKIP_DIRS,
            skip_names=_SKIP_NAMES,
        )
    files: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel_path = path.relative_to(root)
        if set(rel_path.parts) & _SKIP_DIRS:
            continue
        if path.name.lower() in _SKIP_NAMES or path.suffix.lower() not in _TEXT_SUFFIXES:
            continue
        try:
            raw = path.read_bytes()[: 2 * 1024 * 1024]
        except OSError:
            continue
        text = raw.decode("utf-8", errors="replace")
        if "\x00" not in text:
            files[rel_path.as_posix()] = text
    return files


def _atom_section(
    atom: EvidenceQueryAtom,
    files: dict[str, str],
    *,
    max_files_per_atom: int,
) -> str:
    aliases = tuple(value.casefold() for value in atom.aliases)
    terms = _query_terms((atom.name, *atom.aliases))
    hits: list[_Hit] = []
    for rel, text in files.items():
        best = _best_file_hit(rel, text, aliases, terms)
        if best is not None:
            hits.append(best)
    hits.sort(key=lambda item: (-item.score, item.rel, item.line))
    selected = hits[:max_files_per_atom]
    if not selected:
        return ""
    lines = [f"ATOM: {atom.name}", f"INITIAL ALIASES: {', '.join(atom.aliases)}"]
    for hit in selected:
        lines.append(f"FILE: {hit.rel}:{hit.line} SCORE={hit.score}\n{hit.text}")
    return "\n".join(lines)


def _best_file_hit(
    rel: str,
    text: str,
    aliases: tuple[str, ...],
    terms: tuple[str, ...],
) -> _Hit | None:
    lines = text.splitlines()
    best_score = 0
    best_line = 0
    for index, line in enumerate(lines):
        lowered = line.casefold()
        score = sum(8 for alias in aliases if alias and alias in lowered)
        score += sum(2 for term in terms if term in lowered)
        if score <= 0:
            continue
        if Path(rel).suffix.lower() in _CODE_SUFFIXES:
            score += 2
        if _IMPORT_OR_CALL.search(line):
            score += 3
        if score > best_score:
            best_score = score
            best_line = index
    if best_score == 0:
        return None
    start = max(0, best_line - 8)
    end = min(len(lines), best_line + 13)
    numbered = "\n".join(f"{number}: {lines[number - 1]}" for number in range(start + 1, end + 1))
    return _Hit(score=best_score, rel=rel, line=best_line + 1, text=numbered)


def _query_terms(values: tuple[str, ...]) -> tuple[str, ...]:
    terms: set[str] = set()
    for value in values:
        expanded = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", value)
        for term in re.findall(r"[A-Za-z0-9][A-Za-z0-9_.@/-]*", expanded):
            key = term.casefold().strip("._@/-")
            if len(key) >= 3 and key not in _GENERIC_TERMS:
                terms.add(key)
    return tuple(sorted(terms))
