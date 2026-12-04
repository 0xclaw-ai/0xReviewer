"""JS/TS static import/use grounding MVP.

This is a deterministic, dependency-free static rung for JavaScript/TypeScript repos. It is
intentionally conservative: it only reasons about canonical package candidates and simple
import/require sites. It does not execute npm scripts or bundle code.
"""

from __future__ import annotations

import json
from pathlib import Path
import re

from ..repository_files import repository_files
from ..schema import Claim, ClaimVerdict, Evidence, EvidenceKind, Submission, Verdict

_SOURCE_SUFFIXES = {".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs"}
_SKIP_DIRS = {
    ".git",
    "node_modules",
    "bower_components",
    ".next",
    ".nuxt",
    "coverage",
    "build",
    "dist",
    "out",
}
_PACKAGE_SECTIONS = ("dependencies", "devDependencies", "peerDependencies", "optionalDependencies")
_IDENTIFIER_RE = re.compile(r"[A-Za-z_$][A-Za-z0-9_$]*")
_IMPORT_KEYWORDS = {"as", "from", "import", "require", "type"}


class JSStaticGrounder:
    @property
    def backbone_id(self) -> str:
        return "static:js-ts-import-use"

    def ground(self, submission: Submission, claim: Claim) -> ClaimVerdict:
        if not submission.repo_path:
            return self._inc(claim, "no repository to analyze")
        repo = Path(submission.repo_path)
        if not repo.is_dir():
            return self._inc(claim, f"repository path not found: {repo}")

        sources = [
            path
            for path in repository_files(repo, skip_dirs=_SKIP_DIRS)
            if _source_file(repo, path)
        ]
        if not sources:
            return self._inc(claim, "no analyzable JS/TS source files")

        dep = claim.dependency
        package_hits = _package_hits(repo, dep)
        import_sites: list[tuple[str, int, tuple[str, ...], str]] = []
        parse_failed = False
        for path in sources:
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                parse_failed = True
                continue
            rel = path.relative_to(repo).as_posix()
            import_sites.extend(_import_sites(rel, text, dep))

        if not import_sites:
            if parse_failed:
                return self._inc(
                    claim,
                    f"'{dep}' not found, but a source file could not be read",
                )
            if package_hits:
                return self._cem(
                    claim,
                    package_hits[0],
                    f"'{dep}' is declared in package metadata but not imported by JS/TS source",
                )
            return self._cem(claim, repo.name, f"'{dep}' is never imported by JS/TS source")

        for rel, line, bindings, text in import_sites:
            if _used_after_import(text, line, bindings):
                return self._sup(
                    claim,
                    f"{rel}:{line}",
                    f"'{dep}' is imported and used in {rel}",
                )

        rel, line, _, _ = import_sites[0]
        return self._cem(
            claim,
            f"{rel}:{line}",
            f"'{dep}' is imported but no use/call was found in JS/TS source",
        )

    def _sup(self, claim: Claim, pointer: str, detail: str) -> ClaimVerdict:
        return ClaimVerdict(
            claim_id=claim.id,
            verdict=Verdict.SUP,
            rung="static",
            evidence=(Evidence(kind=EvidenceKind.FILE_LINE, pointer=pointer, detail=detail),),
            rationale=detail,
        )

    def _cem(self, claim: Claim, pointer: str, detail: str) -> ClaimVerdict:
        return ClaimVerdict(
            claim_id=claim.id,
            verdict=Verdict.CEM,
            rung="static",
            evidence=(Evidence(kind=EvidenceKind.STATIC, pointer=pointer, detail=detail),),
            rationale=detail,
        )

    def _inc(self, claim: Claim, detail: str) -> ClaimVerdict:
        return ClaimVerdict(
            claim_id=claim.id,
            verdict=Verdict.INC,
            rung="static",
            evidence=(Evidence(kind=EvidenceKind.STATIC, pointer="", detail=detail),),
            rationale=detail,
        )


def _source_file(repo: Path, path: Path) -> bool:
    return (
        path.is_file()
        and path.suffix.lower() in _SOURCE_SUFFIXES
        and not (set(path.relative_to(repo).parts) & _SKIP_DIRS)
    )


def _package_hits(repo: Path, dep: str) -> list[str]:
    hits: list[str] = []
    for path in repository_files(repo, skip_dirs=_SKIP_DIRS):
        if path.name != "package.json":
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        for section in _PACKAGE_SECTIONS:
            deps = data.get(section)
            if isinstance(deps, dict) and dep in deps:
                hits.append(f"{path.relative_to(repo).as_posix()}:{section}")
    return hits


def _import_sites(rel: str, text: str, dep: str) -> list[tuple[str, int, tuple[str, ...], str]]:
    sites: list[tuple[str, int, tuple[str, ...], str]] = []
    dep_pattern = re.escape(dep) + r"(?:/[^'\"]*)?"
    patterns = (
        re.compile(rf"^\s*import\s+(?P<bindings>.+?)\s+from\s+['\"]{dep_pattern}['\"]"),
        re.compile(rf"^\s*import\s+['\"]{dep_pattern}['\"]"),
        re.compile(
            rf"^\s*(?:const|let|var)\s+(?P<bindings>[A-Za-z_$][A-Za-z0-9_$]*)\s*=\s*"
            rf"require\(\s*['\"]{dep_pattern}['\"]\s*\)"
        ),
        re.compile(rf"require\(\s*['\"]{dep_pattern}['\"]\s*\)"),
        re.compile(rf"import\(\s*['\"]{dep_pattern}['\"]\s*\)"),
    )
    lines = text.splitlines()
    for lineno, line in enumerate(lines, start=1):
        for pattern in patterns:
            match = pattern.search(line)
            if not match:
                continue
            bindings = _bindings(match.groupdict().get("bindings") or "")
            sites.append((rel, lineno, bindings, text))
            break
    return sites


def _bindings(raw: str) -> tuple[str, ...]:
    names = [
        token
        for token in _IDENTIFIER_RE.findall(raw)
        if token not in _IMPORT_KEYWORDS
    ]
    return _dedupe(names)


def _used_after_import(text: str, import_line: int, bindings: tuple[str, ...]) -> bool:
    if not bindings:
        return False
    body = "\n".join(
        line for lineno, line in enumerate(text.splitlines(), start=1) if lineno != import_line
    )
    for binding in bindings:
        escaped = re.escape(binding)
        if re.search(rf"\bnew\s+{escaped}\b", body):
            return True
        if re.search(rf"\b{escaped}\s*\(", body):
            return True
        if re.search(rf"\b{escaped}\s*\.", body):
            return True
    return False


def _dedupe(values: list[str]) -> tuple[str, ...]:
    out: list[str] = []
    seen: set[str] = set()
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        out.append(value)
    return tuple(out)
