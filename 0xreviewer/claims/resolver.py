"""Deterministic validation and routing for untrusted ClaimDraft candidates."""

from __future__ import annotations

import ast
from dataclasses import dataclass
import json
from pathlib import Path
import re
import shlex
import tomllib
from typing import Any

from ..baselines.dependencies import (
    canonical_dependency_candidates,
    canonical_js_dependency_candidates,
)
from .models import (
    CandidateKind,
    CandidateValidation,
    ClaimDraft,
    ClaimRoute,
    ResolutionStatus,
    ResolvedClaim,
)
from ..eg.onchain import collect_onchain_anchors
from ..eg.stack import RepoStack, StackProfile, detect_stack
from ..schema import Claim, ClaimType, Submission


_SKIP_DIRS = {
    ".git",
    ".cache",
    ".mypy_cache",
    ".next",
    ".nuxt",
    ".pytest_cache",
    ".ruff_cache",
    ".venv",
    "__pycache__",
    "build",
    "dist",
    "env",
    "node_modules",
    "out",
    "target",
    "venv",
}
_ENTRY_SUFFIXES = {".py", ".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs"}
_ENTRY_META_KEYS = {
    "demo_command",
    "demo_entry",
    "demo_entry_point",
    "entry_point",
    "entry_points",
    "run_command",
}
_JS_IMPORT_PATTERNS = (
    re.compile(r"\bfrom\s*[\"']([^\"']+)[\"']"),
    re.compile(r"\brequire\s*\(\s*[\"']([^\"']+)[\"']\s*\)"),
    re.compile(r"\bimport\s*\(\s*[\"']([^\"']+)[\"']\s*\)"),
    re.compile(r"\bimport\s*[\"']([^\"']+)[\"']"),
)
_REQUIREMENT_NAME = re.compile(r"^([A-Za-z0-9_.-]+)")
_ADDRESS_RE = re.compile(r"^0x[a-fA-F0-9]{40}$")
_TX_HASH_RE = re.compile(r"^0x[a-fA-F0-9]{64}$")
_TRUSTED_ADDRESS_PROVENANCE = {"explicit_demo", "claim", "submission"}
_TRUSTED_TX_PROVENANCE = {"explicit_demo"}
_TRUSTED_CHAIN_PROVENANCE = {"explicit_demo", "claim", "submission"}


@dataclass(frozen=True)
class _RepositoryIndex:
    root: Path | None
    profile: StackProfile
    files: frozenset[str]
    python_imports: dict[str, tuple[str, ...]]
    python_manifests: dict[str, tuple[str, ...]]
    js_imports: dict[str, tuple[str, ...]]
    js_manifests: dict[str, tuple[str, ...]]


class DeterministicClaimResolver:
    """Validate draft candidates from repository facts without consulting an LLM."""

    def resolve(self, submission: Submission, draft: ClaimDraft) -> ResolvedClaim:
        return self._resolve_with_index(submission, draft, _build_repository_index(submission))

    def resolve_many(
        self,
        submission: Submission,
        drafts: tuple[ClaimDraft, ...],
    ) -> tuple[ResolvedClaim, ...]:
        index = _build_repository_index(submission)
        return tuple(self._resolve_with_index(submission, draft, index) for draft in drafts)

    def _resolve_with_index(
        self,
        submission: Submission,
        draft: ClaimDraft,
        index: _RepositoryIndex,
    ) -> ResolvedClaim:
        dependency_validations = _dependency_validations(draft, index)
        demo_entry_validations = _demo_entry_validations(submission, draft, index)
        onchain = _onchain_validations(submission, draft)

        validated_dependency_records = tuple(
            item for item in dependency_validations if item.validated
        )
        validated_entries = _validated_values(demo_entry_validations)
        dependency_resolution = _resolution_status(validated_dependency_records)
        route = _route(
            draft,
            validated_dependency_records,
            onchain[1],
            onchain[2],
        )
        unique_dependency = (
            validated_dependency_records[0].candidate
            if dependency_resolution is ResolutionStatus.UNIQUE
            else None
        )
        explicit_entry = validated_entries[0] if len(validated_entries) == 1 else None
        cem_eligible = bool(
            unique_dependency
            and explicit_entry
            and route in {ClaimRoute.PYTHON_DYNAMIC, ClaimRoute.JS_TS_STATIC}
        )

        diagnostics: list[str] = [
            "LLM draft candidates are query hints only; deterministic validation is not a verdict"
        ]
        if not validated_dependency_records and route is not ClaimRoute.ONCHAIN:
            diagnostics.append("no dependency candidate matched a repository import or manifest")
        if dependency_resolution is ResolutionStatus.AMBIGUOUS:
            diagnostics.append(
                "multiple validated dependency candidates remain; no-call evidence must stay INC"
            )
        if route in {ClaimRoute.PYTHON_DYNAMIC, ClaimRoute.JS_TS_STATIC, ClaimRoute.MULTI_STACK}:
            if not explicit_entry:
                diagnostics.append(
                    "no unique explicit existing demo entry; negative/CEM path is disabled"
                )
        if route is ClaimRoute.ONCHAIN:
            diagnostics.append("on-chain routing never enables a CEM verdict")

        return ResolvedClaim(
            draft=draft,
            route=route,
            stack_primary=index.profile.primary.value,
            stacks=tuple(stack.value for stack in index.profile.stacks),
            dependency_resolution=dependency_resolution,
            dependency_validations=dependency_validations,
            demo_entry_validations=demo_entry_validations,
            chain_validations=onchain[0],
            address_validations=onchain[1],
            tx_hash_validations=onchain[2],
            cem_eligible=cem_eligible,
            negative_dependency=unique_dependency if cem_eligible else None,
            explicit_demo_entry=explicit_entry,
            diagnostics=tuple(diagnostics),
        )


def _dependency_validations(
    draft: ClaimDraft,
    index: _RepositoryIndex,
) -> tuple[CandidateValidation, ...]:
    proposed: dict[tuple[str, str], list[str]] = {}
    stacks = set(index.profile.stacks)
    for raw in draft.dependency_candidates:
        if RepoStack.PYTHON in stacks:
            for candidate in canonical_dependency_candidates(raw):
                proposed.setdefault((RepoStack.PYTHON.value, candidate), []).append(raw)
        if RepoStack.JS_TS in stacks:
            for candidate in canonical_js_dependency_candidates(raw):
                proposed.setdefault((RepoStack.JS_TS.value, candidate), []).append(raw)

    validations: list[CandidateValidation] = []
    for (stack, candidate), raw_values in sorted(proposed.items()):
        if stack == RepoStack.PYTHON.value:
            import_pointers = _python_import_pointers(candidate, index.python_imports)
            manifest_pointers = index.python_manifests.get(_python_package_key(candidate), ())
        else:
            import_pointers = _js_import_pointers(candidate, index.js_imports)
            manifest_pointers = index.js_manifests.get(candidate.lower(), ())
        pointers = _dedupe((*import_pointers, *manifest_pointers))
        sources: list[str] = []
        if import_pointers:
            sources.append("import")
        if manifest_pointers:
            sources.append("manifest")
        validations.append(
            CandidateValidation(
                candidate=candidate,
                kind=CandidateKind.DEPENDENCY,
                validated=bool(pointers),
                stack=stack,
                proposed_as=_dedupe(raw_values),
                sources=tuple(sources),
                pointers=pointers,
            )
        )
    return tuple(validations)


def _demo_entry_validations(
    submission: Submission,
    draft: ClaimDraft,
    index: _RepositoryIndex,
) -> tuple[CandidateValidation, ...]:
    out: list[CandidateValidation] = []
    for proposed in draft.demo_entry_candidates:
        entry = _entry_path(proposed, index.files)
        declaration_pointers = _entry_declaration_pointers(submission, draft, proposed, entry)
        exists = entry is not None and entry in index.files
        sources = []
        pointers = list(declaration_pointers)
        if exists:
            sources.append("repo_file")
            pointers.append(entry)
        if declaration_pointers:
            sources.append("explicit_submission_text")
        out.append(
            CandidateValidation(
                candidate=entry or proposed,
                kind=CandidateKind.DEMO_ENTRY,
                validated=bool(exists and declaration_pointers),
                proposed_as=(proposed,),
                sources=tuple(sources),
                pointers=_dedupe(pointers),
                provenance_trusted=bool(declaration_pointers),
            )
        )
    return tuple(out)


def _onchain_validations(
    submission: Submission,
    draft: ClaimDraft,
) -> tuple[
    tuple[CandidateValidation, ...],
    tuple[CandidateValidation, ...],
    tuple[CandidateValidation, ...],
]:
    probe_claim = Claim(
        id=f"{draft.id}:anchor-probe",
        type=draft.claim_type,
        dependency="claim-router-anchor-probe",
        text="claim-router-anchor-probe",
    )
    anchors = collect_onchain_anchors(submission, probe_claim)

    address_validations = tuple(
        _anchor_validation(
            candidate,
            kind=CandidateKind.ADDRESS,
            pattern=_ADDRESS_RE,
            accepted=set(anchors.addresses),
            provenance=anchors.address_provenance,
            trusted_provenance=_TRUSTED_ADDRESS_PROVENANCE,
        )
        for candidate in draft.address_candidates
    )
    tx_hash_validations = tuple(
        _anchor_validation(
            candidate,
            kind=CandidateKind.TX_HASH,
            pattern=_TX_HASH_RE,
            accepted=set(anchors.tx_hashes),
            provenance=anchors.tx_hash_provenance,
            trusted_provenance=_TRUSTED_TX_PROVENANCE,
        )
        for candidate in draft.tx_hash_candidates
    )

    chain_validations: list[CandidateValidation] = []
    for candidate in draft.chain_candidates:
        matching = [hint for hint in anchors.chain_hints if _chain_matches(candidate, hint)]
        chain_validations.append(
            CandidateValidation(
                candidate=_normalized_chain_candidate(candidate),
                kind=CandidateKind.CHAIN,
                validated=bool(matching),
                proposed_as=(candidate,),
                sources=_dedupe([hint.trust for hint in matching if hint.trust]),
                pointers=_dedupe([hint.origin for hint in matching if hint.origin]),
                provenance_trusted=any(
                    hint.trust in _TRUSTED_CHAIN_PROVENANCE for hint in matching
                ),
            )
        )
    return tuple(chain_validations), address_validations, tx_hash_validations


def _anchor_validation(
    candidate: str,
    *,
    kind: CandidateKind,
    pattern: re.Pattern[str],
    accepted: set[str],
    provenance: tuple[Any, ...],
    trusted_provenance: set[str],
) -> CandidateValidation:
    normalized = candidate.lower()
    matching = [item for item in provenance if item.value == normalized]
    valid = bool(pattern.fullmatch(candidate) and normalized in accepted and matching)
    return CandidateValidation(
        candidate=normalized,
        kind=kind,
        validated=valid,
        proposed_as=(candidate,),
        sources=_dedupe([item.trust for item in matching]),
        pointers=_dedupe([item.source for item in matching]),
        provenance_trusted=valid and any(item.trust in trusted_provenance for item in matching),
    )


def _route(
    draft: ClaimDraft,
    dependencies: tuple[CandidateValidation, ...],
    addresses: tuple[CandidateValidation, ...],
    tx_hashes: tuple[CandidateValidation, ...],
) -> ClaimRoute:
    if draft.claim_type is ClaimType.ONCHAIN_CONTRACT or any(
        item.validated for item in (*addresses, *tx_hashes)
    ):
        return ClaimRoute.ONCHAIN
    stacks = {item.stack for item in dependencies if item.stack}
    if stacks == {RepoStack.PYTHON.value}:
        return ClaimRoute.PYTHON_DYNAMIC
    if stacks == {RepoStack.JS_TS.value}:
        return ClaimRoute.JS_TS_STATIC
    if len(stacks) > 1:
        return ClaimRoute.MULTI_STACK
    return ClaimRoute.UNRESOLVED


def _resolution_status(
    dependencies: tuple[CandidateValidation, ...],
) -> ResolutionStatus:
    if len(dependencies) == 1:
        return ResolutionStatus.UNIQUE
    if len(dependencies) > 1:
        return ResolutionStatus.AMBIGUOUS
    return ResolutionStatus.UNRESOLVED


def _build_repository_index(submission: Submission) -> _RepositoryIndex:
    profile = detect_stack(submission.repo_path)
    root = Path(submission.repo_path) if submission.repo_path else None
    if root is None or not root.is_dir():
        return _RepositoryIndex(root, profile, frozenset(), {}, {}, {}, {})

    files: set[str] = set()
    python_imports: dict[str, list[str]] = {}
    python_manifests: dict[str, list[str]] = {}
    js_imports: dict[str, list[str]] = {}
    js_manifests: dict[str, list[str]] = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file() or _skipped(root, path):
            continue
        rel = path.relative_to(root).as_posix()
        files.add(rel)
        suffix = path.suffix.lower()
        if suffix == ".py":
            _index_python_imports(path, rel, python_imports)
        elif suffix in {".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs"}:
            _index_js_imports(path, rel, js_imports)
        if path.name.lower().startswith("requirements") and suffix == ".txt":
            _index_requirements(path, rel, python_manifests)
        elif path.name.lower() == "pyproject.toml":
            _index_pyproject(path, rel, python_manifests)
        elif path.name.lower() == "package.json":
            _index_package_json(path, rel, js_manifests)

    return _RepositoryIndex(
        root=root,
        profile=profile,
        files=frozenset(files),
        python_imports=_freeze_index(python_imports),
        python_manifests=_freeze_index(python_manifests),
        js_imports=_freeze_index(js_imports),
        js_manifests=_freeze_index(js_manifests),
    )


def _index_python_imports(path: Path, rel: str, target: dict[str, list[str]]) -> None:
    try:
        tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, SyntaxError):
        return
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                _add_index(target, alias.name.lower(), f"{rel}:{node.lineno}")
        elif isinstance(node, ast.ImportFrom) and node.module:
            _add_index(target, node.module.lower(), f"{rel}:{node.lineno}")
            for alias in node.names:
                if alias.name != "*":
                    _add_index(
                        target,
                        f"{node.module}.{alias.name}".lower(),
                        f"{rel}:{node.lineno}",
                    )


def _index_js_imports(path: Path, rel: str, target: dict[str, list[str]]) -> None:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return
    for line_number, line in enumerate(text.splitlines(), start=1):
        for pattern in _JS_IMPORT_PATTERNS:
            for match in pattern.finditer(line):
                package = match.group(1)
                if not package.startswith((".", "/")):
                    _add_index(target, package.lower(), f"{rel}:{line_number}")


def _index_requirements(path: Path, rel: str, target: dict[str, list[str]]) -> None:
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return
    for line_number, line in enumerate(lines, start=1):
        cleaned = line.split("#", 1)[0].strip()
        match = _REQUIREMENT_NAME.match(cleaned)
        if match:
            _add_index(
                target,
                _python_package_key(match.group(1)),
                f"{rel}:{line_number}",
            )


def _index_pyproject(path: Path, rel: str, target: dict[str, list[str]]) -> None:
    try:
        with path.open("rb") as handle:
            parsed = tomllib.load(handle)
    except (OSError, tomllib.TOMLDecodeError):
        return
    project = parsed.get("project") if isinstance(parsed, dict) else None
    if isinstance(project, dict):
        dependencies = project.get("dependencies")
        if isinstance(dependencies, list):
            for dependency in dependencies:
                _index_dependency_text(dependency, rel, target)
        optional = project.get("optional-dependencies")
        if isinstance(optional, dict):
            for values in optional.values():
                if isinstance(values, list):
                    for dependency in values:
                        _index_dependency_text(dependency, rel, target)
    tool = parsed.get("tool") if isinstance(parsed, dict) else None
    poetry = tool.get("poetry") if isinstance(tool, dict) else None
    dependencies = poetry.get("dependencies") if isinstance(poetry, dict) else None
    if isinstance(dependencies, dict):
        for dependency in dependencies:
            if dependency.lower() != "python":
                _add_index(target, _python_package_key(dependency), rel)


def _index_dependency_text(
    dependency: Any,
    pointer: str,
    target: dict[str, list[str]],
) -> None:
    if not isinstance(dependency, str):
        return
    match = _REQUIREMENT_NAME.match(dependency.strip())
    if match:
        _add_index(target, _python_package_key(match.group(1)), pointer)


def _index_package_json(path: Path, rel: str, target: dict[str, list[str]]) -> None:
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return
    if not isinstance(parsed, dict):
        return
    for field in ("dependencies", "devDependencies", "peerDependencies", "optionalDependencies"):
        values = parsed.get(field)
        if not isinstance(values, dict):
            continue
        for dependency in values:
            _add_index(target, str(dependency).lower(), f"{rel}:{field}")


def _python_import_pointers(
    candidate: str,
    imports: dict[str, tuple[str, ...]],
) -> tuple[str, ...]:
    normalized = candidate.lower()
    pointers: list[str] = []
    for imported, values in imports.items():
        if imported == normalized or imported.startswith(normalized + "."):
            pointers.extend(values)
    return _dedupe(pointers)


def _js_import_pointers(
    candidate: str,
    imports: dict[str, tuple[str, ...]],
) -> tuple[str, ...]:
    normalized = candidate.lower()
    pointers: list[str] = []
    for imported, values in imports.items():
        if imported == normalized or imported.startswith(normalized + "/"):
            pointers.extend(values)
    return _dedupe(pointers)


def _entry_path(candidate: str, files: frozenset[str]) -> str | None:
    try:
        tokens = shlex.split(candidate)
    except ValueError:
        tokens = candidate.split()
    for index, token in enumerate(tokens[:-1]):
        if token == "-m":
            module = tokens[index + 1].strip("'\"`()[]{}:,;")
            for rel in (
                module.replace(".", "/") + ".py",
                module.replace(".", "/") + "/__main__.py",
            ):
                if rel in files:
                    return rel
    for token in tokens or (candidate,):
        cleaned = token.strip("'\"`()[]{}:,;").removeprefix("./")
        path = Path(cleaned)
        if path.is_absolute() or ".." in path.parts or path.suffix.lower() not in _ENTRY_SUFFIXES:
            continue
        rel = path.as_posix()
        if rel in files:
            return rel
    return None


def _entry_declaration_pointers(
    submission: Submission,
    draft: ClaimDraft,
    proposed: str,
    entry: str | None,
) -> tuple[str, ...]:
    needles = {proposed}
    if entry:
        needles.update({entry, f"./{entry}"})
    pointers: list[str] = []
    span = draft.source_span
    if any(needle in span.text for needle in needles):
        pointers.append(f"{span.source.value}:{span.start}-{span.end}")
    for pointer, text in (
        ("submission.pitch", submission.pitch),
        ("submission.readme", submission.readme),
    ):
        if any(needle in text for needle in needles):
            pointers.append(pointer)
    for key, value in submission.meta.items():
        if key.lower() not in _ENTRY_META_KEYS:
            continue
        values = value if isinstance(value, (list, tuple)) else (value,)
        if any(any(needle in str(item) for needle in needles) for item in values):
            pointers.append(f"submission.meta.{key}")
    return _dedupe(pointers)


def _chain_matches(candidate: str, hint: Any) -> bool:
    normalized = _normalized_chain_candidate(candidate)
    return normalized in {
        hint.chain_id.lower(),
        _normalized_chain_candidate(hint.name),
        _normalized_chain_candidate(hint.matched),
    }


def _normalized_chain_candidate(value: str) -> str:
    normalized = " ".join(value.lower().replace("_", "-").split())
    for suffix in (" mainnet", " network", " chain"):
        if normalized.endswith(suffix):
            normalized = normalized[: -len(suffix)]
    return normalized


def _python_package_key(value: str) -> str:
    return value.lower().replace("_", "-").replace(".", "-")


def _skipped(root: Path, path: Path) -> bool:
    return bool(set(path.relative_to(root).parts) & _SKIP_DIRS)


def _add_index(target: dict[str, list[str]], key: str, pointer: str) -> None:
    values = target.setdefault(key, [])
    if pointer not in values:
        values.append(pointer)


def _freeze_index(values: dict[str, list[str]]) -> dict[str, tuple[str, ...]]:
    return {key: tuple(pointers) for key, pointers in sorted(values.items())}


def _validated_values(validations: tuple[CandidateValidation, ...]) -> tuple[str, ...]:
    return _dedupe([item.candidate for item in validations if item.validated])


def _dedupe(values: list[str] | tuple[str, ...]) -> tuple[str, ...]:
    out: list[str] = []
    seen: set[str] = set()
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        out.append(value)
    return tuple(out)
