"""Deterministic positive-evidence survey over multi-language repositories."""

from __future__ import annotations

import ast
from collections import deque
from dataclasses import dataclass
from enum import IntEnum
import json
from pathlib import Path
import re

from ..bench.git_snapshot import git_snapshot_texts
from ..claims.evidence_query import EvidenceQueryAtom
from .js_static import _import_sites as _js_import_sites
from .js_static import _used_after_import as _js_used_after_import
from .static import _dep_imports as _python_dep_imports
from .static import _uses as _python_uses
from ..schema import Claim, Submission


_SOURCE_SUFFIXES = {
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
    ".kt",
    ".mjs",
    ".php",
    ".py",
    ".rb",
    ".rs",
    ".sol",
    ".swift",
    ".ts",
    ".tsx",
    ".vue",
}
_CONFIG_SUFFIXES = {".json", ".md", ".mdx", ".rst", ".toml", ".txt", ".yaml", ".yml"}
_SKIP_DIRS = {
    ".git",
    ".hg",
    ".mypy_cache",
    ".next",
    ".nuxt",
    ".pytest_cache",
    ".ruff_cache",
    ".svn",
    ".venv",
    "__pycache__",
    "bower_components",
    "build",
    "coverage",
    "dist",
    "env",
    "node_modules",
    "out",
    "target",
    "venv",
}
_NON_PRODUCTION_PARTS = {
    "docs",
    "examples",
    "fixtures",
    "mocks",
    "samples",
    "template",
    "templates",
    "test",
    "tests",
}
_ENTRY_NAMES = {
    "__main__.py",
    "app.js",
    "app.jsx",
    "app.py",
    "app.ts",
    "index.js",
    "index.jsx",
    "index.ts",
    "index.tsx",
    "main.js",
    "main.jsx",
    "main.py",
    "main.ts",
    "main.tsx",
    "run.py",
    "server.js",
    "server.py",
    "server.ts",
}
_JS_SUFFIXES = (".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs")
_JS_RELATIVE_IMPORT = re.compile(
    r"(?:from\s*|require\s*\(|import\s*\()\s*['\"](?P<path>\.{1,2}/[^'\"]+)['\"]"
)
_JS_LOCAL_IMPORT = re.compile(
    r"(?:from\s*|require\s*\(|import\s*\()\s*['\"](?P<path>[^'\"]+)['\"]"
)
_CALL_WORDS = re.compile(
    r"\b(?:await\s+)?(?:fetch|axios(?:\.(?:get|post|put|patch|delete))?|request|"
    r"invoke|execute|call|send|query|mutate)\s*\(",
    flags=re.IGNORECASE,
)
_STRONG_DEFECT = re.compile(
    r"mock\s+data\s+for\s+now|replace\s+with\s+real|mock\w*(?:data|result|response|"
    r"output|score|transaction|hash)|simulate\w*\s+random\s+(?:score|result|output)|"
    r"generated?\s+mock\s+transaction|return\s+mock\w*",
    flags=re.IGNORECASE,
)
_AI_BYPASS = re.compile(
    r"(?:Simple|RuleBased|Heuristic)DecisionEngine\s*\(",
    flags=re.IGNORECASE,
)
_PARTIAL_GAP = re.compile(
    r"\b(?:not|never)\s+(?:yet\s+)?(?:wired|integrated|implemented|shipped|used)\b|"
    r"\bcurrently\s+disabled\b|\bdisabled\s+(?:because|due|until)\b|"
    r"\bonce\b[^\r\n]{0,80}\bintegrated\b|"
    r"\b(?:future|post[- ]hackathon)\s+work\b|"
    r"\baspirational\b|\bscaffold(?:ing|ed)?\s+only\b|\bcommented\s+out\b|"
    r"\bonly\s+(?:a\s+)?stub\b|\bnot\s+active\b",
    flags=re.IGNORECASE,
)
_PROVIDER_DEFAULT = re.compile(
    r"\b[A-Za-z_][A-Za-z0-9_]*provider[A-Za-z0-9_]*\s*(?::[^=\r\n]+)?=\s*"
    r"['\"](?P<selected>[A-Za-z0-9_.-]+)['\"]",
    flags=re.IGNORECASE,
)
_TERM_STOPWORDS = {
    "agent",
    "application",
    "claim",
    "code",
    "data",
    "dependency",
    "model",
    "service",
    "using",
}


class EvidenceLevel(IntEnum):
    MISSING = 0
    PRESENT = 1
    REPO_INVOKED = 2
    PATH_INVOKED = 3


@dataclass(frozen=True)
class AliasEvidence:
    alias: str
    level: EvidenceLevel
    pointer: str = ""
    detail: str = ""


@dataclass(frozen=True)
class AtomEvidence:
    name: str
    level: EvidenceLevel
    aliases: tuple[AliasEvidence, ...]
    non_production_only: bool = False

    @property
    def best(self) -> AliasEvidence | None:
        if not self.aliases:
            return None
        return max(self.aliases, key=lambda item: (item.level, item.pointer, item.alias))


@dataclass(frozen=True)
class ContributionDefect:
    pointer: str
    kind: str
    detail: str


@dataclass(frozen=True)
class PartialIntegrationGap:
    pointer: str
    kind: str
    detail: str


@dataclass(frozen=True)
class RepositorySurvey:
    atoms: tuple[AtomEvidence, ...]
    entry_files: tuple[str, ...]
    reachable_files: tuple[str, ...]
    contribution_defects: tuple[ContributionDefect, ...] = ()
    partial_gaps: tuple[PartialIntegrationGap, ...] = ()

    def diagnostic(self) -> str:
        return json.dumps(
            {
                "atoms": [
                    {
                        "name": atom.name,
                        "level": atom.level.name.lower(),
                        "best_alias": atom.best.alias if atom.best else None,
                        "aliases": [item.alias for item in atom.aliases],
                        "pointer": atom.best.pointer if atom.best else "",
                        "non_production_only": atom.non_production_only,
                    }
                    for atom in self.atoms
                ],
                "entry_file_count": len(self.entry_files),
                "reachable_file_count": len(self.reachable_files),
                "contribution_defects": [
                    {
                        "pointer": item.pointer,
                        "kind": item.kind,
                        "detail": item.detail,
                    }
                    for item in self.contribution_defects
                ],
                "partial_gaps": [
                    {
                        "pointer": item.pointer,
                        "kind": item.kind,
                        "detail": item.detail,
                    }
                    for item in self.partial_gaps
                ],
            },
            ensure_ascii=False,
            sort_keys=True,
        )


class RepositoryEvidenceSurveyor:
    """Validate proposed aliases and search only for deterministic positive observations."""

    def survey(
        self,
        submission: Submission,
        atoms: tuple[EvidenceQueryAtom, ...],
        *,
        claim: Claim | None = None,
    ) -> RepositorySurvey:
        if not submission.repo_path:
            return RepositorySurvey(atoms=(), entry_files=(), reachable_files=())
        root = Path(submission.repo_path)
        if not root.is_dir():
            return RepositorySurvey(atoms=(), entry_files=(), reachable_files=())

        texts = _repository_texts(root)
        entries = _entry_files(root, texts, submission)
        reachable = _reachable_files(root, texts, entries)
        evidence = tuple(
            _survey_atom(root, texts, reachable, atom) for atom in atoms
        )
        defects = _contribution_defects(texts, reachable, atoms, claim)
        partial_gaps = _partial_integration_gaps(texts, atoms)
        return RepositorySurvey(
            atoms=evidence,
            entry_files=tuple(sorted(entries)),
            reachable_files=tuple(sorted(reachable)),
            contribution_defects=defects,
            partial_gaps=partial_gaps,
        )


def _repository_texts(root: Path) -> dict[str, str]:
    if (root / ".git").exists():
        return git_snapshot_texts(
            root,
            suffixes=_SOURCE_SUFFIXES | _CONFIG_SUFFIXES,
            skip_dirs=_SKIP_DIRS,
        )
    texts: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file() or _skipped(root, path):
            continue
        if path.suffix.lower() not in (_SOURCE_SUFFIXES | _CONFIG_SUFFIXES):
            continue
        try:
            raw = path.read_bytes()[: 2 * 1024 * 1024]
        except OSError:
            continue
        text = raw.decode("utf-8", errors="replace")
        if "\x00" not in text:
            texts[path.relative_to(root).as_posix()] = text
    return texts


def _entry_files(
    root: Path,
    texts: dict[str, str],
    submission: Submission,
) -> set[str]:
    entries: set[str] = set()
    declared = submission.meta.get("entry_points")
    if isinstance(declared, (list, tuple)):
        entries.update(str(value).replace("\\", "/") for value in declared)

    for rel in texts:
        path = Path(rel)
        lowered = rel.lower()
        if path.name.lower() in _ENTRY_NAMES:
            entries.add(rel)
        if re.search(r"(?:^|/)(?:src/)?app/(?:.+/)?(?:page|route)\.(?:jsx?|tsx?)$", lowered):
            entries.add(rel)
        if re.search(r"(?:^|/)(?:src/)?pages/.+\.(?:jsx?|tsx?)$", lowered):
            entries.add(rel)

    for rel, text in texts.items():
        name = Path(rel).name.lower()
        if name == "manifest.json":
            entries.update(_chrome_manifest_entries(root, rel, text, texts))
        elif name == "package.json":
            entries.update(_package_entries(root, rel, text, texts))
    return {entry for entry in entries if entry in texts}


def _chrome_manifest_entries(
    root: Path,
    rel: str,
    text: str,
    texts: dict[str, str],
) -> set[str]:
    del root
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return set()
    if not isinstance(payload, dict):
        return set()
    candidates: list[str] = []
    background = payload.get("background")
    if isinstance(background, dict):
        worker = background.get("service_worker")
        if isinstance(worker, str):
            candidates.append(worker)
        scripts = background.get("scripts")
        if isinstance(scripts, list):
            candidates.extend(str(item) for item in scripts)
    content_scripts = payload.get("content_scripts")
    if isinstance(content_scripts, list):
        for item in content_scripts:
            if isinstance(item, dict) and isinstance(item.get("js"), list):
                candidates.extend(str(value) for value in item["js"])
    base = Path(rel).parent
    return {
        (base / candidate).as_posix()
        for candidate in candidates
        if (base / candidate).as_posix() in texts
    }


def _package_entries(
    root: Path,
    rel: str,
    text: str,
    texts: dict[str, str],
) -> set[str]:
    del root
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return set()
    if not isinstance(payload, dict):
        return set()
    candidates: list[str] = []
    for key in ("main", "browser", "module"):
        value = payload.get(key)
        if isinstance(value, str):
            candidates.append(value)
    scripts = payload.get("scripts")
    if isinstance(scripts, dict):
        for value in scripts.values():
            if not isinstance(value, str):
                continue
            candidates.extend(
                match.group(0)
                for match in re.finditer(r"[A-Za-z0-9_./-]+\.(?:jsx?|tsx?|py)", value)
            )
    base = Path(rel).parent
    resolved: set[str] = set()
    for candidate in candidates:
        normalized = candidate.removeprefix("./")
        path = (base / normalized).as_posix()
        if path in texts:
            resolved.add(path)
    return resolved


def _reachable_files(
    root: Path,
    texts: dict[str, str],
    entries: set[str],
) -> set[str]:
    del root
    aliases = _js_path_aliases(texts)
    edges = {
        rel: _local_edges(rel, text, texts, aliases) for rel, text in texts.items()
    }
    seen = set(entries)
    queue = deque(sorted(entries))
    while queue:
        current = queue.popleft()
        for target in sorted(edges.get(current, ())):
            if target not in seen:
                seen.add(target)
                queue.append(target)
    return seen


def _local_edges(
    rel: str,
    text: str,
    texts: dict[str, str],
    js_aliases: tuple[tuple[str, str], ...],
) -> set[str]:
    suffix = Path(rel).suffix.lower()
    if suffix in _JS_SUFFIXES:
        return _js_local_edges(rel, text, texts, js_aliases)
    if suffix == ".py":
        return _python_local_edges(rel, text, texts)
    return set()


def _js_local_edges(
    rel: str,
    text: str,
    texts: dict[str, str],
    aliases: tuple[tuple[str, str], ...],
) -> set[str]:
    base = Path(rel).parent
    edges: set[str] = set()
    for match in _JS_LOCAL_IMPORT.finditer(text):
        raw = match.group("path")
        bases: list[str] = []
        if raw.startswith("."):
            bases.append((base / raw).as_posix())
        else:
            for prefix, target in aliases:
                if raw.startswith(prefix):
                    bases.append(target + raw[len(prefix) :])
        for base_candidate in bases:
            normalized = Path(base_candidate).as_posix().removeprefix("./")
            candidates = [normalized]
            candidates.extend(normalized + suffix for suffix in _JS_SUFFIXES)
            candidates.extend(f"{normalized}/index{suffix}" for suffix in _JS_SUFFIXES)
            edges.update(candidate for candidate in candidates if candidate in texts)
    return edges


def _js_path_aliases(texts: dict[str, str]) -> tuple[tuple[str, str], ...]:
    aliases: set[tuple[str, str]] = set()
    for rel, text in texts.items():
        if Path(rel).name.casefold() not in {"jsconfig.json", "tsconfig.json"}:
            continue
        try:
            payload = json.loads(text)
        except json.JSONDecodeError:
            continue
        compiler = payload.get("compilerOptions") if isinstance(payload, dict) else None
        paths = compiler.get("paths") if isinstance(compiler, dict) else None
        if not isinstance(paths, dict):
            continue
        config_dir = Path(rel).parent
        base_url = compiler.get("baseUrl", ".")
        base_dir = config_dir / str(base_url)
        for raw_prefix, raw_targets in paths.items():
            if not isinstance(raw_prefix, str) or not isinstance(raw_targets, list):
                continue
            prefix = raw_prefix.removesuffix("*")
            for raw_target in raw_targets:
                if not isinstance(raw_target, str):
                    continue
                target = (base_dir / raw_target.removesuffix("*")).as_posix()
                normalized = target.removeprefix("./")
                if prefix.endswith("/"):
                    normalized = normalized.rstrip("/") + "/"
                aliases.add((prefix, normalized))
    return tuple(sorted(aliases, key=lambda item: (-len(item[0]), item)))


def _python_local_edges(rel: str, text: str, texts: dict[str, str]) -> set[str]:
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return set()
    modules = {
        _python_module(path): path for path in texts if Path(path).suffix.lower() == ".py"
    }
    current_package = _python_package(rel)
    edges: set[str] = set()
    for node in ast.walk(tree):
        names: list[str] = []
        if isinstance(node, ast.Import):
            names.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            prefix = current_package
            for _ in range(max(node.level - 1, 0)):
                prefix = prefix.rsplit(".", 1)[0] if "." in prefix else ""
            module = ".".join(part for part in (prefix, node.module or "") if part)
            if module:
                names.append(module)
                names.extend(f"{module}.{alias.name}" for alias in node.names)
        for name in names:
            for length in range(len(name.split(".")), 0, -1):
                candidate = ".".join(name.split(".")[:length])
                if candidate in modules:
                    edges.add(modules[candidate])
                    break
    return edges


def _survey_atom(
    root: Path,
    texts: dict[str, str],
    reachable: set[str],
    atom: EvidenceQueryAtom,
) -> AtomEvidence:
    del root
    aliases = tuple(_survey_alias(texts, reachable, alias) for alias in atom.aliases)
    level = max((item.level for item in aliases), default=EvidenceLevel.MISSING)
    matching_files = {
        rel
        for rel, text in texts.items()
        if any(_contains_alias(text, alias) or _contains_alias(rel, alias) for alias in atom.aliases)
        and Path(rel).suffix.lower() in _SOURCE_SUFFIXES
    }
    return AtomEvidence(
        name=atom.name,
        level=level,
        aliases=aliases,
        non_production_only=bool(matching_files)
        and all(_non_production(rel) for rel in matching_files),
    )


def _survey_alias(
    texts: dict[str, str],
    reachable: set[str],
    alias: str,
) -> AliasEvidence:
    present: AliasEvidence | None = None
    invoked: AliasEvidence | None = None
    for rel, text in texts.items():
        if not _contains_alias(text, alias) and not _contains_alias(rel, alias):
            continue
        pointer = _first_pointer(rel, text, alias)
        candidate = AliasEvidence(
            alias=alias,
            level=EvidenceLevel.PRESENT,
            pointer=pointer,
            detail="validated literal alias in repository source or configuration",
        )
        if present is None or candidate.pointer < present.pointer:
            present = candidate
        line = _invocation_line(Path(rel), text, alias)
        if line is None or _non_production(rel):
            continue
        level = EvidenceLevel.PATH_INVOKED if rel in reachable else EvidenceLevel.REPO_INVOKED
        candidate = AliasEvidence(
            alias=alias,
            level=level,
            pointer=f"{rel}:{line}",
            detail=(
                "validated invocation in a file reachable from an inferred application entry"
                if level is EvidenceLevel.PATH_INVOKED
                else "validated invocation in production repository source; entry path unresolved"
            ),
        )
        if invoked is None or (candidate.level, candidate.pointer) > (
            invoked.level,
            invoked.pointer,
        ):
            invoked = candidate
    return invoked or present or AliasEvidence(alias=alias, level=EvidenceLevel.MISSING)


def _invocation_line(path: Path, text: str, alias: str) -> int | None:
    suffix = path.suffix.lower()
    if suffix not in _SOURCE_SUFFIXES:
        return None
    if suffix == ".py":
        line = _python_invocation_line(text, alias)
        if line is not None:
            return line
    if suffix in _JS_SUFFIXES:
        line = _js_invocation_line(path.as_posix(), text, alias)
        if line is not None:
            return line
    return _generic_invocation_line(text, alias)


def _python_invocation_line(text: str, alias: str) -> int | None:
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return None
    imports = _python_dep_imports(tree, alias)
    bound = {name for _, name in imports if name != "*"}
    uses = _python_uses(tree, bound)
    if imports and uses:
        return uses[0]
    normalized = _identifier_tail(alias)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        function = node.func
        if isinstance(function, ast.Name) and function.id.casefold() == normalized.casefold():
            return node.lineno
        if isinstance(function, ast.Attribute) and _attribute_text(function).casefold().startswith(
            alias.casefold() + "."
        ):
            return node.lineno
    return None


def _js_invocation_line(rel: str, text: str, alias: str) -> int | None:
    for _, line, bindings, source in _js_import_sites(rel, text, alias):
        if _js_used_after_import(source, line, bindings):
            return line
    return None


def _generic_invocation_line(text: str, alias: str) -> int | None:
    escaped = re.escape(alias)
    tail = re.escape(_identifier_tail(alias))
    patterns = (
        re.compile(rf"\bnew\s+(?:{escaped}|{tail})\b", flags=re.IGNORECASE),
        re.compile(rf"(?<![A-Za-z0-9_])(?:{escaped}|{tail})(?:\.[A-Za-z_$][\w$]*)*\s*\(", flags=re.IGNORECASE),
        re.compile(rf"(?<![A-Za-z0-9_])(?:{escaped}|{tail})\.[A-Za-z_$][\w$]*", flags=re.IGNORECASE),
    )
    for line_number, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if stripped.startswith(("//", "#", "*")):
            continue
        if _contains_alias(line, alias) and _CALL_WORDS.search(line):
            return line_number
        if any(pattern.search(line) for pattern in patterns):
            return line_number
    return None


def _contains_alias(text: str, alias: str) -> bool:
    escaped = re.escape(alias)
    start = r"(?<![A-Za-z0-9_])" if alias[:1].isalnum() else ""
    end = r"(?![A-Za-z0-9_])" if alias[-1:].isalnum() else ""
    return re.search(start + escaped + end, text, flags=re.IGNORECASE) is not None


def _first_pointer(rel: str, text: str, alias: str) -> str:
    for line_number, line in enumerate(text.splitlines(), start=1):
        if _contains_alias(line, alias):
            return f"{rel}:{line_number}"
    return rel


def _attribute_text(node: ast.Attribute | ast.Name) -> str:
    if isinstance(node, ast.Name):
        return node.id
    return f"{_attribute_text(node.value)}.{node.attr}" if isinstance(
        node.value, (ast.Attribute, ast.Name)
    ) else node.attr


def _identifier_tail(alias: str) -> str:
    parts = re.findall(r"[A-Za-z_$][A-Za-z0-9_$]*", alias)
    return parts[-1] if parts else alias


def _python_module(rel: str) -> str:
    module = rel[:-3].replace("/", ".")
    return module[: -len(".__init__")] if module.endswith(".__init__") else module


def _python_package(rel: str) -> str:
    module = _python_module(rel)
    if rel.endswith("/__init__.py"):
        return module
    return module.rsplit(".", 1)[0] if "." in module else ""


def _non_production(rel: str) -> bool:
    path = Path(rel)
    name = path.name.casefold()
    stem = path.stem.casefold()
    parts = {part.casefold() for part in path.parts}
    return bool(
        parts & _NON_PRODUCTION_PARTS
        or any(part.endswith(("-template", "_template")) for part in parts)
        or name.startswith(("test_", "test-"))
        or ".test." in name
        or ".spec." in name
        or stem.startswith(("seed", "fixture"))
        or stem in {"sponsors", "sample_data", "mock_data"}
    )


def _skipped(root: Path, path: Path) -> bool:
    return bool(set(path.relative_to(root).parts) & _SKIP_DIRS)


def _contribution_defects(
    texts: dict[str, str],
    reachable: set[str],
    atoms: tuple[EvidenceQueryAtom, ...],
    claim: Claim | None,
) -> tuple[ContributionDefect, ...]:
    terms = _semantic_terms(
        tuple(
            value
            for atom in atoms
            for value in (atom.name, *atom.aliases)
        )
        + ((claim.text, claim.dependency) if claim is not None else ())
    )
    ai_claim = _is_ai_claim(atoms, claim)
    defects: list[ContributionDefect] = []
    for rel in sorted(reachable):
        if _non_production(rel) or rel not in texts:
            continue
        lines = texts[rel].splitlines()
        for index, line in enumerate(lines):
            marker = _STRONG_DEFECT.search(line)
            bypass = _AI_BYPASS.search(line) if ai_claim else None
            if marker is None and bypass is None:
                continue
            start = max(0, index - 80)
            end = min(len(lines), index + 81)
            window = "\n".join(lines[start:end]).casefold()
            if marker is not None and not any(term in window for term in terms):
                continue
            kind = "ai_engine_bypass" if bypass is not None else "mock_or_hardcoded_output"
            defects.append(
                ContributionDefect(
                    pointer=f"{rel}:{index + 1}",
                    kind=kind,
                    detail=line.strip()[:240],
                )
            )
    return tuple(defects[:8])


def _partial_integration_gaps(
    texts: dict[str, str],
    atoms: tuple[EvidenceQueryAtom, ...],
) -> tuple[PartialIntegrationGap, ...]:
    gaps: list[PartialIntegrationGap] = []
    for rel, text in sorted(texts.items()):
        lines = text.splitlines()
        for index, line in enumerate(lines):
            marker = _PARTIAL_GAP.search(line)
            if marker is None:
                continue
            # A nearby component name is insufficient: dependency documentation often
            # lists unrelated unsupported features. The incomplete statement itself
            # must identify a claim atom before it can affect the claim verdict.
            if not any(_atom_occurs(line, atom) for atom in atoms):
                continue
            gaps.append(
                PartialIntegrationGap(
                    pointer=f"{rel}:{index + 1}",
                    kind="explicit_incomplete_component",
                    detail=line.strip()[:240],
                )
            )
        for match in _PROVIDER_DEFAULT.finditer(text):
            selected = match.group("selected")
            line_number = text.count("\n", 0, match.start()) + 1
            start = max(0, line_number - 12)
            end = min(len(lines), line_number + 11)
            window = "\n".join(lines[start:end])
            inactive = [
                atom
                for atom in atoms
                if _atom_occurs(window, atom) and not _atom_occurs(selected, atom)
            ]
            if not inactive:
                continue
            gaps.append(
                PartialIntegrationGap(
                    pointer=f"{rel}:{line_number}",
                    kind="inactive_provider_default",
                    detail=f"selected provider is {selected!r}",
                )
            )
    return tuple(gaps[:8])


def _atom_occurs(text: str, atom: EvidenceQueryAtom) -> bool:
    values = (atom.name, *atom.aliases)
    return any(_contains_alias(text, value) for value in values if len(value) >= 3)


def _semantic_terms(values: tuple[str, ...]) -> tuple[str, ...]:
    terms: set[str] = set()
    for value in values:
        expanded = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", value)
        for term in re.findall(r"[A-Za-z][A-Za-z0-9_-]+", expanded):
            key = term.casefold()
            if len(key) >= 4 and key not in _TERM_STOPWORDS:
                terms.add(key)
    return tuple(sorted(terms))


def _is_ai_claim(
    atoms: tuple[EvidenceQueryAtom, ...],
    claim: Claim | None,
) -> bool:
    text = " ".join(
        [*(atom.name for atom in atoms), claim.text if claim is not None else ""]
    ).casefold()
    return any(
        marker in text
        for marker in (" ai ", "openai", "anthropic", "claude", "langchain", "llm")
    )
