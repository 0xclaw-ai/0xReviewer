"""Build and compile the trusted workspace contract for autonomous dynamic review."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import tomllib

from .dynamic_models import (
    CompiledDynamicRecipe,
    DynamicClaimTarget,
    DynamicClaimTier,
    DynamicVerificationProposal,
    DynamicWorkspace,
    RepositorySnapshot,
)
from ..baselines.dependencies import (
    DependencyCandidateGroup,
    dependency_candidate_groups,
    dependency_groups_cover_clue,
)
from ..bench.repo_pins import repo_pin_for, repository_snapshot_error
from ..bench.repos import RepoMaterialization, github_repo_specs
from ..bench.real_labeled import RealLabeledRecord


_SKIP = {
    ".git",
    ".cache",
    ".mypy_cache",
    ".next",
    ".pytest_cache",
    ".ruff_cache",
    ".venv",
    "__pycache__",
    "build",
    "dist",
    "env",
    "node_modules",
    "venv",
}
_PACKAGE_OVERRIDES = {
    "google.genai": "google-genai",
    "google.generativeai": "google-generativeai",
    "psycopg2": "psycopg2-binary",
    "PIL": "pillow",
    "cv2": "opencv-python",
    "yaml": "pyyaml",
}
_CLAIM_ALIASES = {
    "google.genai": ("gemini", "geminiai", "google genai", "google-genai"),
    "google.generativeai": (
        "gemini",
        "google generative ai",
        "google-generativeai",
    ),
    "psycopg2": ("postgres", "postgresql", "psycopg"),
    "fastapi": ("fastapi", "fast api"),
}
_ENV_NAME = re.compile(r"\b[A-Z][A-Z0-9_]{2,127}\b")
_PACKAGE = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)")
_IDENTIFIER_PATH = re.compile(r"^[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*$")
_DANGEROUS_ENV_NAMES = {
    "BASH_ENV",
    "ENV",
    "LD_LIBRARY_PATH",
    "LD_PRELOAD",
    "PATH",
    "PIP_CONFIG_FILE",
    "PYTHONHOME",
    "PYTHONPATH",
    "PYTHONSTARTUP",
    "SHELLOPTS",
}


class DynamicWorkspaceError(ValueError):
    pass


class DynamicRecipeCompileError(ValueError):
    pass


def build_dynamic_workspace(
    record: RealLabeledRecord,
    materializations: tuple[RepoMaterialization, ...],
    *,
    repo_pins_path: str | Path,
    max_targets: int = 3,
) -> DynamicWorkspace:
    """Index every pinned repository without silently selecting the first one."""

    specs = github_repo_specs(record.repo_url)
    by_index = {
        item.repo_index: item
        for item in materializations
        if item.submission_id == record.id and item.status == "available" and item.local_path
    }
    repositories: list[RepositorySnapshot] = []
    diagnostics: list[str] = []
    for repo_index, spec in enumerate(specs):
        materialized = by_index.get(repo_index)
        if materialized is None or not materialized.local_path:
            diagnostics.append(f"repo-{repo_index}: cached repository is unavailable")
            continue
        pin = repo_pin_for(repo_pins_path, record.id, spec.canonical_url)
        if pin is None:
            diagnostics.append(f"repo-{repo_index}: trusted submission-time pin is unavailable")
            continue
        root = Path(materialized.local_path)
        actual = _git_head(root)
        if actual != pin.commit_sha:
            diagnostics.append(
                f"repo-{repo_index}: cached HEAD {actual or 'unknown'} does not match pin "
                f"{pin.commit_sha}"
            )
            continue
        snapshot_error = repository_snapshot_error(root)
        if snapshot_error is not None:
            diagnostics.append(f"repo-{repo_index}: {snapshot_error}")
            continue
        repositories.append(
            _index_repository(
                repo_index=repo_index,
                canonical_url=spec.canonical_url,
                commit_sha=pin.commit_sha,
                root=root,
            )
        )
    if diagnostics:
        raise DynamicWorkspaceError("; ".join(diagnostics))
    if not repositories:
        raise DynamicWorkspaceError("no trusted repository snapshot")

    all_targets = _claim_targets(record, tuple(repositories))
    if not all_targets:
        raise DynamicWorkspaceError(
            "no Python dependency named by the claim matched a pinned repository import/manifest"
        )
    targets = all_targets[:max_targets]
    groups = dependency_candidate_groups(record.claim.dependency)
    represented = {item.semantic_key for item in all_targets}
    expected = {group.key for group in groups if group.python_candidates}
    uncovered = tuple(sorted(expected - represented))
    scope_complete = dependency_groups_cover_clue(record.claim.dependency, groups) and not uncovered
    return DynamicWorkspace(
        submission_id=record.id,
        claim_text=record.claim.text,
        repositories=tuple(repositories),
        targets=targets,
        eligible_target_count=len(all_targets),
        targets_truncated=len(all_targets) > len(targets),
        claim_scope_complete=scope_complete,
        uncovered_semantic_keys=uncovered,
    )


def compile_dynamic_proposal(
    proposal: DynamicVerificationProposal,
    workspace: DynamicWorkspace,
) -> tuple[CompiledDynamicRecipe, ...]:
    repositories = {item.repo_index: item for item in workspace.repositories}
    targets = {(item.claim_id, item.import_name, item.package_name): item for item in workspace.targets}
    compiled: list[CompiledDynamicRecipe] = []
    seen: set[tuple[str, str]] = set()
    for recipe in proposal.recipes:
        key = (recipe.claim_id, recipe.import_name)
        if key in seen:
            raise DynamicRecipeCompileError(f"duplicate recipe for {key!r}")
        seen.add(key)
        target = targets.get((recipe.claim_id, recipe.import_name, recipe.package_name))
        if target is None:
            raise DynamicRecipeCompileError("recipe does not match a compiler-owned claim target")
        repository = repositories.get(recipe.repo_index)
        if repository is None or recipe.repo_index not in target.repo_indices:
            raise DynamicRecipeCompileError("recipe selected an invalid repository for the target")
        if recipe.repo_index != target.preferred_repo_index:
            raise DynamicRecipeCompileError(
                "recipe must use the compiler-selected preferred repository for the target"
            )
        if recipe.repo_commit != repository.commit_sha:
            raise DynamicRecipeCompileError("recipe commit does not match the trusted repo pin")
        recipe = _canonicalize_dotted_entry(recipe, repository)
        _compile_paths(recipe, repository)
        _compile_setup(recipe, repository)
        _compile_action(recipe)
        _json_bound(recipe.action.args, "action args")
        _json_bound(recipe.action.kwargs, "action kwargs")
        _json_bound(recipe.action.payload, "action payload")
        material = {
            "claim_id": recipe.claim_id,
            "repo_index": recipe.repo_index,
            "repo_commit": recipe.repo_commit,
            "import_name": recipe.import_name,
            "package_name": recipe.package_name,
            "workdir": recipe.workdir,
            "setup": recipe.setup.model_dump(mode="json"),
            "action": recipe.action.model_dump(mode="json"),
            "install_packages": list(
                repository.manifests.get(recipe.setup.manifest_path, ())
            ),
        }
        plan_hash = hashlib.sha256(
            json.dumps(material, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()[:16]
        explicit = any(
            value and str(value).lower() in workspace.claim_text.lower()
            for value in (
                recipe.action.entry,
                recipe.action.module,
                recipe.action.callable,
                recipe.action.route,
            )
        )
        compiled.append(
            CompiledDynamicRecipe(
                recipe=recipe,
                canonical_url=repository.canonical_url,
                install_packages=repository.manifests.get(recipe.setup.manifest_path, ()),
                explicit_action=explicit,
                plan_hash=plan_hash,
            )
        )
    return tuple(compiled)


def _index_repository(
    *,
    repo_index: int,
    canonical_url: str,
    commit_sha: str,
    root: Path,
) -> RepositorySnapshot:
    files: list[str] = []
    directories: set[str] = {"."}
    imports: dict[str, list[str]] = {}
    manifests: dict[str, tuple[str, ...]] = {}
    text_for_env: list[str] = []
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root)
        if any(part in _SKIP for part in rel.parts):
            continue
        rel_text = rel.as_posix()
        if path.is_dir():
            directories.add(rel_text)
            continue
        if not path.is_file():
            continue
        files.append(rel_text)
        if path.suffix == ".py":
            _index_imports(path, repo_index, rel_text, imports)
        if path.name.lower().startswith("requirements") and path.suffix.lower() == ".txt":
            manifests[rel_text] = _requirements_packages(path)
        elif path.name.lower() == "pyproject.toml":
            manifests[rel_text] = _pyproject_packages(path)
        if path.suffix.lower() in {".py", ".md", ".toml", ".yaml", ".yml", ".env"}:
            try:
                text_for_env.append(path.read_text(encoding="utf-8", errors="replace")[:100_000])
            except OSError:
                pass
    allowed_env = tuple(sorted(set(_ENV_NAME.findall("\n".join(text_for_env)))))
    return RepositorySnapshot(
        repo_index=repo_index,
        canonical_url=canonical_url,
        commit_sha=commit_sha,
        local_path=str(root),
        files=tuple(files),
        directories=tuple(sorted(directories)),
        imports={name: tuple(dict.fromkeys(pointers)) for name, pointers in sorted(imports.items())},
        manifests=manifests,
        allowed_env_names=allowed_env,
    )


def _index_imports(
    path: Path,
    repo_index: int,
    rel: str,
    target: dict[str, list[str]],
) -> None:
    try:
        tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, SyntaxError):
        return
    for node in ast.walk(tree):
        names: list[str] = []
        if isinstance(node, ast.Import):
            names.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.append(node.module)
            names.extend(f"{node.module}.{alias.name}" for alias in node.names if alias.name != "*")
        for name in names:
            target.setdefault(name, []).append(
                f"repo[{repo_index}:{rel}]:{getattr(node, 'lineno', 1)}"
            )


def _requirements_packages(path: Path) -> tuple[str, ...]:
    out: list[str] = []
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ()
    for line in lines:
        value = line.split("#", 1)[0].strip()
        match = _PACKAGE.match(value)
        if match and not value.startswith(("-", "http:", "https:", "git+")):
            out.append(match.group(1).lower())
    return tuple(dict.fromkeys(out))


def _pyproject_packages(path: Path) -> tuple[str, ...]:
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, tomllib.TOMLDecodeError):
        return ()
    raw = data.get("project", {}).get("dependencies", [])
    out = []
    for value in raw if isinstance(raw, list) else []:
        normalized = str(value).strip()
        if " @ " in normalized or normalized.startswith(("http:", "https:", "git+")):
            continue
        match = _PACKAGE.match(normalized)
        if match:
            out.append(match.group(1).lower())
    return tuple(dict.fromkeys(out))


def _claim_targets(
    record: RealLabeledRecord,
    repositories: tuple[RepositorySnapshot, ...],
) -> tuple[DynamicClaimTarget, ...]:
    claim = record.claim.text.lower()
    groups = dependency_candidate_groups(record.claim.dependency)
    by_identity: dict[tuple[str, str], dict[str, object]] = {}
    for repository in repositories:
        manifest_packages = {
            package for packages in repository.manifests.values() for package in packages
        }
        for import_name, pointers in repository.imports.items():
            package = _package_for_import(import_name, manifest_packages)
            if package is None:
                continue
            aliases = _aliases(import_name, package)
            matched = [alias for alias in aliases if alias in claim]
            if not matched:
                continue
            key = (import_name, package)
            item = by_identity.setdefault(
                key,
                {
                    "repos": set(),
                    "repo_scores": {},
                    "pointers": [],
                    "score": 0,
                    "aliases": set(),
                },
            )
            item["repos"].add(repository.repo_index)  # type: ignore[union-attr]
            repo_scores = item["repo_scores"]  # type: ignore[assignment]
            repo_scores[repository.repo_index] = (  # type: ignore[index]
                repo_scores.get(repository.repo_index, 0) + len(pointers)  # type: ignore[union-attr]
            )
            item["pointers"].extend(pointers)  # type: ignore[union-attr]
            item["aliases"].update(matched)  # type: ignore[union-attr]
            item["score"] = max(  # type: ignore[call-overload]
                int(item["score"]),
                max(len(alias) for alias in matched),
            )
    ranked = sorted(
        by_identity.items(),
        key=lambda item: (-int(item[1]["score"]), item[0][0].count("."), item[0][0]),
    )
    out: list[DynamicClaimTarget] = []
    roots_seen: set[str] = set()
    for (import_name, package), info in ranked:
        root = import_name.split(".", 1)[0]
        # Prefer the shortest indexed module over imported classes from the same package.
        # Parent namespaces without a matching manifest package (for example ``google``)
        # were already filtered, so ``google.genai`` remains eligible.
        if root in roots_seen:
            continue
        roots_seen.add(root)
        digest = hashlib.sha256(
            f"{record.claim.id}|{import_name}|{package}".encode("utf-8")
        ).hexdigest()[:12]
        tier = (
            DynamicClaimTier.PRODUCT_BEHAVIOR
            if import_name in {"google.genai", "google.generativeai"}
            else DynamicClaimTier.DEPENDENCY_INVOCATION
        )
        preferred_repo = max(
            info["repo_scores"],  # type: ignore[arg-type]
            key=lambda index: (info["repo_scores"][index], -index),  # type: ignore[index]
        )
        out.append(
            DynamicClaimTarget(
                claim_id=f"{record.claim.id}:{digest}",
                source_claim_id=record.claim.id,
                text=record.claim.text,
                semantic_key=_semantic_key(import_name, package, groups),
                import_name=import_name,
                package_name=package,
                tier=tier,
                repo_indices=tuple(sorted(info["repos"])),
                preferred_repo_index=preferred_repo,
                pointers=tuple(dict.fromkeys(info["pointers"])),
            )
        )
    return tuple(out)


def _semantic_key(
    import_name: str,
    package: str,
    groups: tuple[DependencyCandidateGroup, ...],
) -> str:
    """Return a deterministic claim-atom key without trusting the exploration agent."""

    normalized_package = package.lower().replace("_", "-")
    for group in groups:
        for candidate in group.python_candidates:
            normalized_candidate = candidate.lower().replace("_", "-")
            if (
                import_name == candidate
                or import_name.startswith(candidate + ".")
                or normalized_package == normalized_candidate
            ):
                return group.key
    return normalized_package


def _package_for_import(import_name: str, packages: set[str]) -> str | None:
    override = _PACKAGE_OVERRIDES.get(import_name)
    if override and override.lower() in packages:
        return override
    root = import_name.split(".", 1)[0]
    normalized = root.replace("_", "-").lower()
    if normalized in packages:
        return normalized
    return None


def _aliases(import_name: str, package: str) -> tuple[str, ...]:
    aliases = {
        import_name.lower(),
        package.lower(),
        import_name.split(".")[-1].lower(),
        package.lower().replace("-", " "),
    }
    aliases.update(_CLAIM_ALIASES.get(import_name, ()))
    return tuple(sorted((item for item in aliases if len(item) >= 4), key=len, reverse=True))


def _compile_paths(recipe, repository: RepositorySnapshot) -> None:
    workdir = _safe_relative(recipe.workdir, "workdir")
    entry = _safe_relative(recipe.action.entry, "entry")
    if workdir.as_posix() not in repository.directories:
        raise DynamicRecipeCompileError("workdir is not an indexed repository directory")
    if entry.as_posix() not in repository.files or entry.suffix != ".py":
        raise DynamicRecipeCompileError("entry is not an indexed Python file")
    if recipe.action.module and recipe.action.module not in _entry_modules(entry, workdir):
        raise DynamicRecipeCompileError("module does not resolve to the indexed Python entry")
    if recipe.setup.manifest_path:
        manifest = _safe_relative(recipe.setup.manifest_path, "manifest")
        if manifest.as_posix() not in repository.manifests:
            raise DynamicRecipeCompileError("manifest is not an indexed Python manifest")


def _canonicalize_dotted_entry(recipe, repository: RepositorySnapshot):
    entry = recipe.action.entry
    if entry in repository.files or "/" in entry or entry.endswith(".py"):
        return recipe
    module_path = entry.replace(".", "/")
    roots = [PurePosixPath(".")]
    if recipe.workdir != ".":
        roots.insert(0, PurePosixPath(recipe.workdir))
    candidates = tuple(
        (root / suffix).as_posix()
        for root in roots
        for suffix in (module_path + ".py", module_path + "/__init__.py")
    )
    matches = [candidate for candidate in candidates if candidate in repository.files]
    if len(matches) != 1:
        return recipe
    action = recipe.action.model_copy(
        update={
            "entry": matches[0],
            "module": recipe.action.module or entry,
        }
    )
    return recipe.model_copy(update={"action": action})


def _compile_setup(recipe, repository: RepositorySnapshot) -> None:
    allowed_packages = {
        package for packages in repository.manifests.values() for package in packages
    }
    extras = tuple(package.lower() for package in recipe.setup.extra_packages)
    if any(package not in allowed_packages for package in extras):
        raise DynamicRecipeCompileError("extra package is not declared by an indexed manifest")
    manifest_packages = (
        set(repository.manifests.get(recipe.setup.manifest_path, ()))
        if recipe.setup.manifest_path
        else set()
    )
    if recipe.package_name.lower() not in manifest_packages and recipe.package_name.lower() not in extras:
        raise DynamicRecipeCompileError("setup does not install the target package")
    allowed_env = set(repository.allowed_env_names)
    if any(item.name not in allowed_env for item in recipe.setup.required_env):
        raise DynamicRecipeCompileError("required env name is not present in trusted repository text")
    if any(_dangerous_env(item.name) for item in recipe.setup.required_env):
        raise DynamicRecipeCompileError("required env name can alter the replay execution environment")


def _compile_action(recipe) -> None:
    action = recipe.action
    if action.module and _IDENTIFIER_PATH.fullmatch(action.module) is None:
        raise DynamicRecipeCompileError("module is not a dotted Python identifier")
    if action.callable and _IDENTIFIER_PATH.fullmatch(action.callable) is None:
        raise DynamicRecipeCompileError("callable is not a dotted Python identifier")
    if action.method and action.method.upper() not in {"GET", "POST", "PUT", "PATCH", "DELETE"}:
        raise DynamicRecipeCompileError("unsupported ASGI method")


def _safe_relative(value: str, label: str) -> PurePosixPath:
    path = PurePosixPath(value)
    if value == ".":
        return path
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise DynamicRecipeCompileError(f"{label} must stay inside the selected repository")
    return path


def _entry_modules(entry: PurePosixPath, workdir: PurePosixPath) -> set[str]:
    candidates = {entry}
    if workdir.as_posix() != ".":
        try:
            candidates.add(entry.relative_to(workdir))
        except ValueError:
            pass
    out: set[str] = set()
    for path in candidates:
        parts = list(path.with_suffix("").parts)
        if parts and parts[-1] == "__init__":
            parts.pop()
        if parts:
            out.add(".".join(parts))
    return out


def _dangerous_env(name: str) -> bool:
    return (
        name in _DANGEROUS_ENV_NAMES
        or name.startswith("DYLD_")
        or name.startswith("GIT_CONFIG_")
    )


def _json_bound(value: object, label: str) -> None:
    try:
        encoded = json.dumps(value, ensure_ascii=False)
    except (TypeError, ValueError) as exc:
        raise DynamicRecipeCompileError(f"{label} is not JSON serializable") from exc
    if len(encoded) > 16_000:
        raise DynamicRecipeCompileError(f"{label} exceeds 16,000 characters")


def _git_head(root: Path) -> str | None:
    completed = subprocess.run(
        ["git", "-c", f"safe.directory={root.resolve()}", "-C", str(root), "rev-parse", "HEAD"],
        check=False,
        capture_output=True,
        text=True,
        timeout=5,
    )
    value = completed.stdout.strip().lower()
    return value if completed.returncode == 0 and re.fullmatch(r"[0-9a-f]{40}", value) else None
