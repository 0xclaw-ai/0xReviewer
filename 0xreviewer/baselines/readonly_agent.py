"""T3: a read-only code agent baseline.

This baseline gives an LLM bounded repository excerpts and asks it to judge a claim without
running code, installing dependencies, or using network access. It is intentionally a baseline
opponent only: its output is never deterministic CEM evidence and must never be used as an
acceptance gate for self-evolution.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

from .base import Baseline
from .dependencies import canonical_dependency_candidates
from .metadata_llm import metadata_context
from .text_llm import parse_verdict
from ..harness.backends import LLMBackend
from ..repository_files import repository_files
from ..schema import Claim, ClaimVerdict, Evidence, EvidenceKind, Submission, Verdict

_PROMPT = (Path(__file__).parent / "prompts" / "readonly_agent.txt").read_text(
    encoding="utf-8"
)

_SKIP_DIRS = {
    ".git",
    ".hg",
    ".svn",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".mypy_cache",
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

_SOURCE_SUFFIXES = {
    ".py",
    ".js",
    ".jsx",
    ".ts",
    ".tsx",
    ".mjs",
    ".cjs",
    ".sol",
    ".rs",
    ".go",
    ".java",
    ".kt",
    ".swift",
    ".dart",
    ".rb",
    ".php",
    ".cs",
}

_TEXT_SUFFIXES = _SOURCE_SUFFIXES | {
    ".json",
    ".toml",
    ".yml",
    ".yaml",
    ".md",
    ".mdx",
    ".rst",
    ".txt",
    ".lock",
}

_CONFIG_NAMES = {
    "package.json",
    "requirements.txt",
    "pyproject.toml",
    "poetry.lock",
    "pipfile",
    "pipfile.lock",
    "environment.yml",
    "environment.yaml",
    "conda.yml",
    "dockerfile",
    "compose.yaml",
    "docker-compose.yml",
    "hardhat.config.js",
    "hardhat.config.ts",
    "foundry.toml",
    "truffle-config.js",
    "next.config.js",
    "next.config.ts",
    "vite.config.js",
    "vite.config.ts",
}

_ENTRY_NAMES = {
    "main.py",
    "app.py",
    "__main__.py",
    "run.py",
    "server.py",
    "index.js",
    "index.ts",
    "app.js",
    "app.ts",
    "main.js",
    "main.ts",
}

_STOP_WORDS = {
    "api",
    "app",
    "claim",
    "claims",
    "code",
    "demo",
    "dependency",
    "model",
    "project",
    "sdk",
    "the",
    "this",
    "uses",
    "using",
    "with",
}

_SECRET_ASSIGNMENT = re.compile(
    r"(?im)(?P<prefix>\b(?:api[_-]?key|access[_-]?token|auth[_-]?token|client[_-]?secret|"
    r"password|private[_-]?key)\b\s*[:=]\s*)(?P<quote>['\"])(?P<value>[^'\"\r\n]+)(?P=quote)"
)
_SECRET_TOKEN = re.compile(
    r"(?i)\b(?:sk-[A-Za-z0-9_-]{16,}|gh[opsu]_[A-Za-z0-9]{20,}|"
    r"Bearer\s+[A-Za-z0-9._~-]{20,})\b"
)
_PRIVATE_KEY_BLOCK = re.compile(
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----",
    flags=re.DOTALL,
)


@dataclass(frozen=True)
class ReadOnlyRepoContext:
    text: str
    files: tuple[str, ...]
    truncated: bool


class ReadOnlyAgentJudge(Baseline):
    id = "t3_readonly_agent"

    def __init__(
        self,
        backend: LLMBackend,
        *,
        max_files: int = 24,
        max_file_chars: int = 4000,
        max_total_chars: int = 50000,
    ) -> None:
        super().__init__(backend)
        self.prompt_template = _PROMPT
        self._max_files = max_files
        self._max_file_chars = max_file_chars
        self._max_total_chars = max_total_chars

    def judge(self, submission: Submission, claim: Claim) -> ClaimVerdict:
        repo_context = build_readonly_repo_context(
            submission,
            claim,
            max_files=self._max_files,
            max_file_chars=self._max_file_chars,
            max_total_chars=self._max_total_chars,
        )
        if not repo_context.files:
            detail = "no repository files available for read-only agent context"
            return ClaimVerdict(
                claim_id=claim.id,
                verdict=Verdict.INC,
                rung="read_only_agent",
                evidence=(Evidence(kind=EvidenceKind.TEXT, pointer="repo_context", detail=detail),),
                rationale=detail,
            )

        prompt = _PROMPT.format(
            metadata=metadata_context(submission),
            pitch=submission.pitch,
            readme=submission.readme,
            claim_type=claim.type.value,
            dependency=claim.dependency,
            claim=claim.text,
            demo_anchor=claim.demo_anchor or "not provided",
            repo_context=repo_context.text,
        )
        out = self.backend.complete(prompt)
        return ClaimVerdict(
            claim_id=claim.id,
            verdict=parse_verdict(out),
            rung="read_only_agent",
            evidence=(
                Evidence(
                    kind=EvidenceKind.TEXT,
                    pointer="repo_context",
                    detail=(
                        f"read {len(repo_context.files)} files"
                        f"{' (truncated)' if repo_context.truncated else ''}; "
                        f"model rationale: {out[:400]}"
                    ),
                ),
            ),
            rationale=out[:500],
        )


def build_readonly_repo_context(
    submission: Submission,
    claim: Claim,
    *,
    max_files: int = 24,
    max_file_chars: int = 4000,
    max_total_chars: int = 50000,
) -> ReadOnlyRepoContext:
    """Collect deterministic, bounded read-only file excerpts for T3."""
    if not submission.repo_path:
        return ReadOnlyRepoContext(text="repo unavailable", files=(), truncated=False)
    repo = Path(submission.repo_path)
    if not repo.is_dir():
        return ReadOnlyRepoContext(text=f"repo path not found: {repo}", files=(), truncated=False)

    tokens = _claim_tokens(claim)
    scored: list[tuple[int, str, str]] = []
    for path in repository_files(repo, skip_dirs=_SKIP_DIRS):
        if not _analyzable(repo, path):
            continue
        rel = path.relative_to(repo).as_posix()
        if not _candidate_file(path, rel, tokens):
            continue
        score = _base_score(path, rel)
        text = _read_text(path, max_chars=max(max_file_chars, 20000))
        if text is None:
            continue
        score += _token_score(rel, text, tokens)
        if score <= 0:
            continue
        scored.append((score, rel, text))

    selected: list[str] = []
    chunks: list[str] = []
    total = 0
    truncated = False
    for score, rel, text in sorted(scored, key=lambda item: (-item[0], item[1])):
        if len(selected) >= max_files:
            truncated = True
            break
        clipped = _clip(text, max_file_chars)
        chunk = f"[FILE {rel} score={score}]\n{clipped}"
        needed = len(chunk) + (2 if chunks else 0)
        if total + needed > max_total_chars:
            truncated = True
            break
        selected.append(rel)
        chunks.append(chunk)
        total += needed

    if not chunks:
        return ReadOnlyRepoContext(text="no readable source or metadata files selected", files=(), truncated=False)
    if truncated:
        chunks.append("[CONTEXT TRUNCATED]")
    return ReadOnlyRepoContext(text="\n\n".join(chunks), files=tuple(selected), truncated=truncated)


def _analyzable(repo: Path, path: Path) -> bool:
    rel_parts = path.relative_to(repo).parts
    if set(rel_parts) & _SKIP_DIRS:
        return False
    if path.name.startswith(".") and path.suffix not in {".env"}:
        return False
    return True


def _base_score(path: Path, rel: str) -> int:
    name = path.name.lower()
    suffix = path.suffix.lower()
    score = 0
    if name in _CONFIG_NAMES or rel.lower().startswith("readme"):
        score += 70
    if suffix in _SOURCE_SUFFIXES:
        score += 40
    if name in _ENTRY_NAMES:
        score += 20
    if "test" in {part.lower() for part in path.parts} or name.startswith("test_"):
        score -= 15
    score -= min(rel.count("/"), 6)
    return score


def _candidate_file(path: Path, rel: str, tokens: tuple[str, ...]) -> bool:
    name = path.name.lower()
    suffix = path.suffix.lower()
    lowered_rel = rel.lower()
    return (
        name in _CONFIG_NAMES
        or lowered_rel.startswith("readme")
        or suffix in _TEXT_SUFFIXES
        or any(token in lowered_rel for token in tokens)
    )


def _token_score(rel: str, text: str, tokens: tuple[str, ...]) -> int:
    lowered_rel = rel.lower()
    lowered_text = text.lower()
    score = 0
    for token in tokens:
        if token in lowered_rel:
            score += 80
        if token in lowered_text:
            score += 120
    return score


def _claim_tokens(claim: Claim) -> tuple[str, ...]:
    values: list[str] = [claim.dependency, claim.text]
    for candidate in canonical_dependency_candidates(claim.dependency):
        values.extend(
            (
                candidate,
                candidate.replace(".", "/"),
                candidate.replace("_", "-"),
                candidate.rsplit(".", 1)[-1],
            )
        )
    tokens: list[str] = []
    for value in values:
        lowered = value.lower()
        if len(lowered) >= 3:
            tokens.append(lowered)
        for part in re.split(r"[^a-zA-Z0-9_]+", lowered):
            if len(part) >= 3 and part not in _STOP_WORDS:
                tokens.append(part)
    return _dedupe(tokens)


def _read_text(path: Path, *, max_chars: int) -> str | None:
    try:
        with path.open("rb") as f:
            raw = f.read(max_chars * 4)
    except OSError:
        return None
    text = raw.decode("utf-8", errors="replace")
    if "\x00" in text:
        return None
    return sanitize_repository_text(text)[:max_chars]


def sanitize_repository_text(text: str) -> str:
    """Remove credential values while preserving repository code and ordinary literals."""
    sanitized = _PRIVATE_KEY_BLOCK.sub("[REDACTED PRIVATE KEY]", text)
    sanitized = _SECRET_ASSIGNMENT.sub(
        lambda match: f"{match.group('prefix')}{match.group('quote')}[REDACTED]"
        f"{match.group('quote')}",
        sanitized,
    )
    return _SECRET_TOKEN.sub("[REDACTED TOKEN]", sanitized)


def _clip(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "\n[FILE TRUNCATED]"


def _dedupe(values: list[str]) -> tuple[str, ...]:
    out: list[str] = []
    seen: set[str] = set()
    for value in values:
        if value in seen:
            continue
        out.append(value)
        seen.add(value)
    return tuple(out)
