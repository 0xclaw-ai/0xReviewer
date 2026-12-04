"""Build a bounded deterministic Python repository index for LLM query planning."""

from __future__ import annotations

import ast
import hashlib
import json
import os
from pathlib import Path
import re
import sys

from .models import (
    DemoActionCandidate,
    DemoActionType,
    EntryProvenance,
    IndexedDependencyCandidate,
    PythonCodeSnippet,
    PythonEntryCandidate,
    PythonImportFact,
    PythonPackageCandidate,
    PythonProjectIndex,
    SourceUnit,
    SourceUnitKind,
)
from ..schema import Submission


_SKIP_DIRS = {
    ".git",
    ".cache",
    ".mypy_cache",
    ".next",
    ".pytest_cache",
    ".ruff_cache",
    ".tox",
    ".venv",
    "__pycache__",
    "build",
    "dist",
    "env",
    "node_modules",
    "target",
    "venv",
}
_ENTRY_NAMES = {"main.py", "app.py", "run.py", "server.py", "__main__.py"}
_MANIFEST_NAMES = {"pyproject.toml", "requirements.txt", "setup.cfg", "setup.py"}
_ARTIFACT_SUFFIXES = {".bpmn", ".json", ".uiproj", ".xaml"}
_PATH_TOKEN = re.compile(r"(?<![\w/.-])([A-Za-z0-9_./-]+\.py)\b")
_UVICORN = re.compile(r"\buvicorn\s+([A-Za-z_][A-Za-z0-9_.]*):[A-Za-z_]\w*", re.I)
_PACKAGE_OVERRIDES = {
    "langchain_core": "langchain-core",
    "langchain_mistralai": "langchain-mistralai",
}
_SETUP_MARKERS = (
    "pip install",
    "poetry install",
    "uv sync",
    "api_key=",
    "api key",
    "export ",
)
_DEMO_MARKERS = ("uvicorn ", "python -m ", "python3 -m ", "start the ", "run the ")
_ASGI_METHODS = {"get", "post", "put", "patch", "delete"}
_MAX_PAYLOAD_CHARS = 16_000
_MAX_SOURCE_UNITS = 400
_MAX_ARTIFACT_FILES = 500
_FUTURE_SECTIONS = {"future enhancements", "roadmap", "planned enhancements"}
_FUTURE_SECTION_MARKERS = ("future", "roadmap", "scale vision", "what's next")
_FUTURE_TEXT_MARKERS = (
    "aims to ",
    "designed to become",
    "envisioned as",
    "plan to ",
    "planned to be",
    "plans to ",
    "will focus on",
)
_CONTEXT_SECTION_MARKERS = ("challenges", "inspiration", "what we learned")
_CONTEXT_SECTIONS = {
    "problem statement",
    "repository structure",
    "sample output",
    "source",
    "getting started",
    "prerequisites",
    "installation",
    "contributing",
    "license",
    "team",
}
_COMPONENT_SECTIONS = {
    "artificial intelligence",
    "automation",
    "backend",
    "security frameworks",
    "technology stack",
    "built with",
}
_ASSERTION_SECTIONS = {"key features"}
_ACTION_WORDS = (
    "analy",
    "collect",
    "confirm",
    "convert",
    "coordinat",
    "deliver",
    "ensur",
    "generat",
    "identif",
    "initiat",
    "integrat",
    "map",
    "orchestrat",
    "perform",
    "priorit",
    "process",
    "produc",
    "return",
    "review",
    "support",
    "validat",
    "verif",
)


def build_python_project_index(
    submission: Submission,
    *,
    max_python_files: int = 500,
    max_manifests: int = 20,
) -> PythonProjectIndex:
    repo = Path(submission.repo_path or "")
    if not repo.is_dir():
        return PythonProjectIndex(
            repo_path=str(repo),
            files_scanned=0,
            diagnostics=("repository path is unavailable",),
        )

    python_files: list[Path] = []
    manifests: list[Path] = []
    artifact_files: list[str] = []
    truncated = False
    for root, dirs, files in os.walk(repo):
        dirs[:] = sorted(item for item in dirs if item not in _SKIP_DIRS)
        for name in sorted(files):
            path = Path(root) / name
            if name.endswith(".py"):
                if len(python_files) >= max_python_files:
                    truncated = True
                    continue
                python_files.append(path)
            if name.lower() in _MANIFEST_NAMES or name.lower().startswith("requirements"):
                if len(manifests) < max_manifests:
                    manifests.append(path)
                else:
                    truncated = True
            if path.suffix.lower() in _ARTIFACT_SUFFIXES:
                if len(artifact_files) < _MAX_ARTIFACT_FILES:
                    artifact_files.append(path.relative_to(repo).as_posix())
                else:
                    truncated = True

    imports: dict[str, list[str]] = {}
    snippets: list[PythonCodeSnippet] = []
    inferred_entries: dict[str, PythonEntryCandidate] = {}
    parsed_sources: dict[str, tuple[str, ast.AST]] = {}
    for path in python_files:
        rel = path.relative_to(repo).as_posix()
        try:
            source = path.read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(source)
        except (OSError, SyntaxError):
            continue
        parsed_sources[rel] = (source, tree)
        if path.name in _ENTRY_NAMES or _has_main_guard(tree):
            candidate = _entry_candidate(repo, path, EntryProvenance.INFERRED, ())
            inferred_entries[candidate.id] = candidate
        for node in ast.walk(tree):
            names: tuple[str, ...] = ()
            if isinstance(node, ast.Import):
                names = tuple(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = (node.module,)
            for name in names:
                root_name = name.split(".", 1)[0]
                pointer = f"{rel}:{getattr(node, 'lineno', 1)}"
                imports.setdefault(root_name, []).append(pointer)
                if root_name not in sys.stdlib_module_names and len(snippets) < 20:
                    snippets.append(_snippet(source, rel, getattr(node, "lineno", 1)))

    explicit_paths = _explicit_entry_paths(submission, repo, python_files)
    entries: dict[str, PythonEntryCandidate] = dict(inferred_entries)
    for path, pointers in explicit_paths:
        candidate = _entry_candidate(repo, path, EntryProvenance.EXPLICIT, pointers)
        entries[candidate.id] = candidate
        for key, existing in list(entries.items()):
            if existing.rel_path == candidate.rel_path and key != candidate.id:
                entries.pop(key)

    ordered_entries = tuple(
        sorted(
            entries.values(),
            key=lambda item: (
                0 if item.provenance is EntryProvenance.EXPLICIT else 1,
                len(Path(item.rel_path).parts),
                item.rel_path,
            ),
        )
    )
    import_facts = tuple(
        PythonImportFact(module=name, pointers=tuple(dict.fromkeys(pointers)))
        for name, pointers in sorted(imports.items())
    )
    local_modules = {path.stem for path in python_files}
    local_modules.update(path.parent.name for path in python_files if path.parent != repo)
    inferred_packages = tuple(
        PythonPackageCandidate(
            import_name=fact.module,
            package_name=_PACKAGE_OVERRIDES.get(
                fact.module,
                fact.module.replace("_", "-"),
            ),
            pointers=fact.pointers,
        )
        for fact in import_facts
        if fact.module not in sys.stdlib_module_names and fact.module not in local_modules
    )
    dependency_candidates = tuple(
        _dependency_candidate(item) for item in inferred_packages
    )
    source_units = _source_units(submission, dependency_candidates)
    actions = _action_candidates(
        submission,
        ordered_entries,
        parsed_sources,
        dependency_candidates,
    )
    return PythonProjectIndex(
        repo_path=str(repo),
        files_scanned=len(python_files),
        truncated=truncated,
        manifests=tuple(sorted(path.relative_to(repo).as_posix() for path in manifests)),
        artifact_files=tuple(sorted(artifact_files)),
        imports=import_facts,
        snippets=tuple(snippets),
        inferred_packages=inferred_packages,
        entries=ordered_entries,
        source_units=source_units,
        dependency_candidates=dependency_candidates,
        actions=actions,
        diagnostics=("index truncated at configured limits",) if truncated else (),
    )


def _dependency_candidate(item: PythonPackageCandidate) -> IndexedDependencyCandidate:
    aliases = {item.import_name, item.package_name}
    pieces = re.split(r"[_.-]+", item.import_name.lower())
    aliases.update(piece for piece in pieces if len(piece) >= 4 and piece != "core")
    if "mistral" in item.import_name.lower():
        aliases.update(("mistral", "mistral ai"))
    digest = hashlib.sha256(item.import_name.encode("utf-8")).hexdigest()[:12]
    return IndexedDependencyCandidate(
        id=f"indexed-dep:{digest}",
        import_name=item.import_name,
        package_name=item.package_name,
        aliases=tuple(sorted(aliases)),
        pointers=item.pointers,
    )


def _source_units(
    submission: Submission,
    dependencies: tuple[IndexedDependencyCandidate, ...],
) -> tuple[SourceUnit, ...]:
    units: list[SourceUnit] = []
    for source_name, text in (("pitch", submission.pitch), ("readme", submission.readme)):
        cursor = 0
        fenced = False
        headings: dict[int, str] = {}
        list_context: SourceUnitKind | None = None
        for raw_line in text.splitlines(keepends=True):
            line = raw_line.rstrip("\r\n")
            stripped = line.strip()
            if stripped.startswith("```"):
                fenced = not fenced
                cursor += len(raw_line)
                continue
            if not fenced and stripped.startswith("#"):
                list_context = None
                level = len(stripped) - len(stripped.lstrip("#"))
                heading = stripped[level:].strip().strip("*").lower()
                headings = {key: value for key, value in headings.items() if key < level}
                if heading:
                    headings[level] = heading
                cursor += len(raw_line)
                continue
            section = " > ".join(headings[key] for key in sorted(headings)) or None
            is_list_item = bool(re.match(r"^\s*(?:[-*+]\s+|\d+[.)]\s+)", line))
            cleaned = re.sub(r"^(?:\s*>\s*|\s*[-*+]\s+|\s*\d+[.)]\s+)", "", line)
            cleaned = cleaned.strip().strip("*").strip()
            if not cleaned:
                cursor += len(raw_line)
                continue
            local = line.find(cleaned)
            if local < 0:
                local = len(line) - len(line.lstrip())
                cleaned = line[local:].strip()
            start = cursor + local
            end = start + len(cleaned)
            candidate_ids = _candidate_ids_for_text(cleaned, dependencies)
            kind = _source_kind(
                cleaned,
                candidate_ids,
                fenced=fenced,
                section=section,
                source=source_name,
            )
            if is_list_item and list_context in {
                SourceUnitKind.CONTEXT,
                SourceUnitKind.FUTURE,
            }:
                kind = list_context
            elif not is_list_item:
                list_context = (
                    kind
                    if cleaned.endswith(":")
                    and kind in {SourceUnitKind.CONTEXT, SourceUnitKind.FUTURE}
                    else None
                )
            digest = hashlib.sha256(
                f"{source_name}|{start}|{end}|{cleaned}".encode("utf-8")
            ).hexdigest()[:12]
            units.append(
                SourceUnit(
                    id=f"source:{digest}",
                    source=source_name,
                    start=start,
                    end=end,
                    text=cleaned,
                    kind=kind,
                    section=section,
                    dependency_candidate_ids=candidate_ids,
                )
            )
            cursor += len(raw_line)
    return tuple(units[:_MAX_SOURCE_UNITS])


def _candidate_ids_for_text(
    text: str,
    dependencies: tuple[IndexedDependencyCandidate, ...],
) -> tuple[str, ...]:
    normalized = _normalized(text)
    return tuple(
        item.id
        for item in dependencies
        if any(_normalized(alias) in normalized for alias in item.aliases if len(_normalized(alias)) >= 4)
    )


def _source_kind(
    text: str,
    candidate_ids: tuple[str, ...],
    *,
    fenced: bool,
    section: str | None,
    source: str,
) -> SourceUnitKind:
    lowered = text.lower()
    section_parts = {item.strip() for item in (section or "").lower().split(">")}
    if any(marker in lowered for marker in _FUTURE_TEXT_MARKERS):
        return SourceUnitKind.FUTURE
    if section_parts & _FUTURE_SECTIONS or any(
        marker in part for part in section_parts for marker in _FUTURE_SECTION_MARKERS
    ):
        return SourceUnitKind.FUTURE
    if section_parts & _CONTEXT_SECTIONS or any(
        marker in part for part in section_parts for marker in _CONTEXT_SECTION_MARKERS
    ):
        return SourceUnitKind.CONTEXT
    if any(marker in lowered for marker in _SETUP_MARKERS):
        return SourceUnitKind.SETUP
    if any(marker in lowered for marker in _DEMO_MARKERS):
        return SourceUnitKind.DEMO
    if source == "pitch" and lowered.startswith(("project:", "event:")):
        return SourceUnitKind.CONTEXT
    if fenced:
        return SourceUnitKind.CONTEXT
    if text.strip("-—– ") == "":
        return SourceUnitKind.CONTEXT
    if section_parts & _COMPONENT_SECTIONS:
        return SourceUnitKind.COMPONENT_LIST
    if "claimed dependency clues:" in lowered or len(candidate_ids) >= 3:
        return SourceUnitKind.COMPONENT_LIST
    if candidate_ids and len(text.split()) <= 2:
        return SourceUnitKind.COMPONENT_LIST
    if text.startswith(("├", "└", "│", "┌", "┐", "┘", "┤", "┬", "┴")):
        return SourceUnitKind.CONTEXT
    if lowered.endswith(":") or lowered in {"the solution combines"}:
        return SourceUnitKind.COMPONENT_LIST
    if section_parts & _ASSERTION_SECTIONS:
        return SourceUnitKind.ASSERTION
    if source == "pitch":
        return SourceUnitKind.ASSERTION
    if " for " in lowered or "powered by" in lowered:
        return SourceUnitKind.ASSERTION
    if lowered.startswith(("a ", "an ", "the ", "this ", "these ")) and any(
        word in lowered for word in _ACTION_WORDS
    ):
        return SourceUnitKind.ASSERTION
    if len(text.split()) <= 5 and not lowered.startswith(_ACTION_WORDS):
        return SourceUnitKind.COMPONENT_LIST
    return SourceUnitKind.ASSERTION


def _normalized(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.lower())


def _has_main_guard(tree: ast.AST) -> bool:
    for node in ast.walk(tree):
        if not isinstance(node, ast.If):
            continue
        try:
            expression = ast.unparse(node.test)
        except (AttributeError, ValueError):
            continue
        if "__name__" in expression and "__main__" in expression:
            return True
    return False


def _action_candidates(
    submission: Submission,
    entries: tuple[PythonEntryCandidate, ...],
    parsed_sources: dict[str, tuple[str, ast.AST]],
    dependencies: tuple[IndexedDependencyCandidate, ...],
) -> tuple[DemoActionCandidate, ...]:
    payloads = _payload_candidates(submission, parsed_sources)
    out: list[DemoActionCandidate] = []
    for entry in entries:
        source_tree = parsed_sources.get(entry.rel_path)
        if source_tree is None:
            continue
        _source, tree = source_tree
        coverage = _action_dependency_ids(entry.rel_path, parsed_sources, dependencies)
        coverage_imports = tuple(
            item.import_name for item in dependencies if item.id in coverage
        )
        out.append(
            _action(
                entry,
                DemoActionType.MODULE_STARTUP,
                pointers=entry.pointers,
                dependency_candidate_ids=coverage,
                dependency_imports=coverage_imports,
            )
        )
        if _has_main_guard(tree):
            out.append(
                _action(
                    entry,
                    DemoActionType.SCRIPT_MAIN,
                    pointers=(*entry.pointers, f"{entry.rel_path}:__main__"),
                    dependency_candidate_ids=coverage,
                    dependency_imports=coverage_imports,
                )
            )
        for app_name, handler, method, route, line, accepts_payload in _asgi_routes(tree):
            if accepts_payload and not payloads:
                continue
            payload, payload_pointer = payloads[0] if accepts_payload else (None, None)
            explicit = entry.provenance is EntryProvenance.EXPLICIT and route in submission.readme
            provenance = EntryProvenance.EXPLICIT if explicit else EntryProvenance.INFERRED
            pointer = f"{entry.rel_path}:{line}"
            out.append(
                _action(
                    entry,
                    DemoActionType.ASGI_REQUEST,
                    provenance=provenance,
                    pointers=(
                        *entry.pointers,
                        pointer,
                        *((payload_pointer,) if payload_pointer else ()),
                    ),
                    dependency_candidate_ids=coverage,
                    dependency_imports=coverage_imports,
                    app_name=app_name,
                    handler_name=handler,
                    method=method,
                    route=route,
                    payload=payload,
                    payload_pointer=payload_pointer,
                )
            )
    priority = {
        DemoActionType.ASGI_REQUEST: 0,
        DemoActionType.SCRIPT_MAIN: 1,
        DemoActionType.MODULE_STARTUP: 2,
    }
    return tuple(sorted(out, key=lambda item: (priority[item.type], item.entry_id, item.id)))


def _action(
    entry: PythonEntryCandidate,
    action_type: DemoActionType,
    *,
    provenance: EntryProvenance | None = None,
    pointers: tuple[str, ...] = (),
    dependency_candidate_ids: tuple[str, ...] = (),
    dependency_imports: tuple[str, ...] = (),
    app_name: str | None = None,
    handler_name: str | None = None,
    method: str | None = None,
    route: str | None = None,
    payload: dict | None = None,
    payload_pointer: str | None = None,
) -> DemoActionCandidate:
    material = f"{entry.id}|{action_type.value}|{method}|{route}|{handler_name}|{payload_pointer}"
    digest = hashlib.sha256(material.encode("utf-8")).hexdigest()[:12]
    return DemoActionCandidate(
        id=f"action:{digest}",
        type=action_type,
        entry_id=entry.id,
        provenance=provenance or entry.provenance,
        pointers=tuple(dict.fromkeys(pointers)),
        dependency_candidate_ids=dependency_candidate_ids,
        dependency_imports=dependency_imports,
        app_name=app_name,
        handler_name=handler_name,
        method=method,
        route=route,
        payload=payload,
        payload_pointer=payload_pointer,
    )


def _asgi_routes(tree: ast.AST) -> tuple[tuple[str, str, str, str, int, bool], ...]:
    routes: list[tuple[str, str, str, str, int, bool]] = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for decorator in node.decorator_list:
            if not isinstance(decorator, ast.Call) or not isinstance(decorator.func, ast.Attribute):
                continue
            if decorator.func.attr.lower() not in _ASGI_METHODS or not decorator.args:
                continue
            if not isinstance(decorator.func.value, ast.Name):
                continue
            route = decorator.args[0]
            if not isinstance(route, ast.Constant) or not isinstance(route.value, str):
                continue
            routes.append(
                (
                    decorator.func.value.id,
                    node.name,
                    decorator.func.attr.upper(),
                    route.value,
                    node.lineno,
                    bool(node.args.args),
                )
            )
    return tuple(routes)


def _action_dependency_ids(
    entry: str,
    parsed_sources: dict[str, tuple[str, ast.AST]],
    dependencies: tuple[IndexedDependencyCandidate, ...],
) -> tuple[str, ...]:
    import_names = _reachable_imports(entry, parsed_sources, set())
    return tuple(item.id for item in dependencies if item.import_name in import_names)


def _reachable_imports(
    rel: str,
    parsed_sources: dict[str, tuple[str, ast.AST]],
    seen: set[str],
) -> set[str]:
    if rel in seen or rel not in parsed_sources:
        return set()
    seen.add(rel)
    _source, tree = parsed_sources[rel]
    out: set[str] = set()
    parent = Path(rel).parent
    for node in ast.walk(tree):
        names: tuple[str, ...] = ()
        if isinstance(node, ast.Import):
            names = tuple(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names = (node.module,)
        for name in names:
            root = name.split(".", 1)[0]
            sibling = (parent / f"{root}.py").as_posix()
            if sibling in parsed_sources:
                out.update(_reachable_imports(sibling, parsed_sources, seen))
            else:
                out.add(root)
    return out


def _payload_candidates(
    submission: Submission,
    parsed_sources: dict[str, tuple[str, ast.AST]],
) -> tuple[tuple[dict, str], ...]:
    out: list[tuple[dict, str]] = []
    for rel, (_source, tree) in parsed_sources.items():
        for node in ast.walk(tree):
            if not isinstance(node, (ast.Assign, ast.AnnAssign)):
                continue
            value = node.value
            try:
                literal = ast.literal_eval(value)
            except (ValueError, TypeError, SyntaxError):
                continue
            parsed = _json_dict(literal)
            if parsed is not None:
                out.append((parsed, f"{rel}:{node.lineno}"))
    for match in re.finditer(r"```json\s*(\{.*?\})\s*```", submission.readme, re.I | re.S):
        parsed = _json_dict(match.group(1))
        if parsed is not None:
            out.append((parsed, f"submission.readme:{match.start(1)}"))
    return tuple(out[:10])


def _json_dict(value: object) -> dict | None:
    if isinstance(value, str):
        if len(value) > _MAX_PAYLOAD_CHARS:
            return None
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return None
    if not isinstance(value, dict):
        return None
    try:
        encoded = json.dumps(value, ensure_ascii=False)
    except (TypeError, ValueError):
        return None
    return value if len(encoded) <= _MAX_PAYLOAD_CHARS else None


def _explicit_entry_paths(
    submission: Submission,
    repo: Path,
    python_files: list[Path],
) -> list[tuple[Path, tuple[str, ...]]]:
    by_rel = {path.relative_to(repo).as_posix(): path for path in python_files}
    by_suffix: dict[str, list[Path]] = {}
    for path in python_files:
        rel = path.relative_to(repo).as_posix()
        by_suffix.setdefault(rel, []).append(path)
        by_suffix.setdefault(path.name, []).append(path)

    sources: list[tuple[str, str]] = [("submission.pitch", submission.pitch)]
    if submission.readme:
        sources.append(("submission.readme", submission.readme))
    for key in ("demo_command", "demo_entry", "entry_point", "entry_points", "run_command"):
        value = submission.meta.get(key)
        if isinstance(value, str):
            sources.append((f"submission.meta.{key}", value))
        elif isinstance(value, (list, tuple)):
            sources.extend((f"submission.meta.{key}", str(item)) for item in value)

    found: dict[str, list[str]] = {}
    for source, text in sources:
        for token in _PATH_TOKEN.findall(text):
            cleaned = token.removeprefix("./")
            matches = [by_rel[cleaned]] if cleaned in by_rel else by_suffix.get(cleaned, [])
            if len(matches) == 1:
                rel = matches[0].relative_to(repo).as_posix()
                found.setdefault(rel, []).append(source)
        for module in _UVICORN.findall(text):
            suffix = module.replace(".", "/") + ".py"
            matches = [
                path for path in python_files if path.relative_to(repo).as_posix().endswith(suffix)
            ]
            if len(matches) == 1:
                rel = matches[0].relative_to(repo).as_posix()
                found.setdefault(rel, []).append(source)
    return [(repo / rel, tuple(dict.fromkeys(pointers))) for rel, pointers in sorted(found.items())]


def _entry_candidate(
    repo: Path,
    path: Path,
    provenance: EntryProvenance,
    pointers: tuple[str, ...],
) -> PythonEntryCandidate:
    rel = path.relative_to(repo).as_posix()
    digest = hashlib.sha256(f"{rel}|{provenance.value}".encode()).hexdigest()[:12]
    return PythonEntryCandidate(
        id=f"entry:{digest}",
        rel_path=rel,
        module=_module_name(repo, path),
        provenance=provenance,
        pointers=pointers,
    )


def _snippet(source: str, rel_path: str, line: int) -> PythonCodeSnippet:
    lines = source.splitlines()
    start = max(line - 3, 0)
    end = min(line + 2, len(lines))
    text = "\n".join(f"{index + 1}: {lines[index]}" for index in range(start, end))
    return PythonCodeSnippet(pointer=f"{rel_path}:{line}", text=text[:1200])


def _module_name(repo: Path, path: Path) -> str | None:
    parts = path.with_suffix("").relative_to(repo).parts
    if not parts or not all(part.isidentifier() for part in parts):
        return None
    current = path.parent
    while current != repo:
        if not (current / "__init__.py").is_file():
            return None
        current = current.parent
    return ".".join(parts)
