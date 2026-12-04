"""Static reachability grounding for Python: the always-available grounding rung.

Deterministic. Given a repository and a claimed dependency, it decides whether the
dependency is imported and used in a module reachable from the STATED entry point(s)
(tasks/todo.md, M2 decision A). No code is executed and no language model is consulted;
the verdict is a function of the AST alone, which is what keeps it an honest, reproducible
gate -- and what makes it the panel-required standalone linter baseline.

Precision over recall: clear cases (absent / dead import / reachable use) get SUP or CEM
with a file:line pointer; anything it cannot resolve (no entry point, parse failure) is INC
rather than a guess.
"""

from __future__ import annotations

import ast
from collections import deque
from pathlib import Path

from ..schema import (
    Claim,
    ClaimVerdict,
    Evidence,
    EvidenceKind,
    Submission,
    Verdict,
)

_SKIP_DIRS = {
    ".git", "__pycache__", "venv", ".venv", "env", "node_modules", "build", "dist", ".tox",
}
_ENTRY_BASENAMES = {"main.py", "app.py", "__main__.py", "run.py"}


class StaticGrounder:
    """Decide a claim from static import/call reachability. Stateless; safe to reuse."""

    def ground(self, submission: Submission, claim: Claim) -> ClaimVerdict:
        if not submission.repo_path:
            return self._inc(claim, "no repository to analyze")
        repo = Path(submission.repo_path)
        if not repo.is_dir():
            return self._inc(claim, f"repository path not found: {repo}")

        files: dict[str, ast.Module] = {}
        parse_failed = False
        for path in sorted(repo.rglob("*.py")):
            if not _analyzable(repo, path):
                continue
            try:
                files[_rel(repo, path)] = ast.parse(
                    path.read_text(encoding="utf-8", errors="replace")
                )
            except SyntaxError:
                parse_failed = True
                continue
        if not files:
            return self._inc(claim, "no analyzable Python files")

        rel_by_mod = {_dotted(rel): rel for rel in files}
        entries = self._entries(files, submission)
        if not entries:
            return self._inc(claim, "no stated entry point found")

        edges = {rel: _local_imports(rel, tree, rel_by_mod) for rel, tree in files.items()}
        reachable = _bfs(entries, edges)

        dep = claim.dependency
        imports = {
            rel: sites
            for rel, tree in files.items()
            if (sites := _dep_imports(tree, dep))
        }
        if not imports:
            if parse_failed:
                return self._inc(
                    claim,
                    f"'{dep}' not found, but a source file failed to parse; cannot confirm absence",
                )
            return self._cem(
                claim, EvidenceKind.STATIC, repo.name,
                f"'{dep}' is never imported anywhere (absent)",
            )

        star_on_path = False
        for rel in sorted(reachable):
            if rel not in imports:
                continue
            bound = {name for (_, name) in imports[rel]}
            if "*" in bound:
                star_on_path = True
            uses = _uses(files[rel], bound - {"*"})
            if uses:
                return self._sup(
                    claim, f"{rel}:{uses[0]}",
                    f"'{dep}' is imported and used in {rel}, reachable from the entry point",
                )
        if star_on_path:
            return self._inc(
                claim,
                f"'{dep}' is star-imported on the entry path; "
                "its use cannot be confirmed statically",
            )

        reachable_importers = sorted(rel for rel in imports if rel in reachable)
        if reachable_importers:
            rel0 = reachable_importers[0]
            detail = f"'{dep}' is imported but never used on a reachable path (dead import)"
        else:
            rel0 = min(imports)
            detail = f"'{dep}' is imported only outside the reachable entry path"
        line0 = imports[rel0][0][0]
        return self._cem(claim, EvidenceKind.FILE_LINE, f"{rel0}:{line0}", detail)

    def _entries(self, files: dict[str, ast.Module], submission: Submission) -> set[str]:
        declared = submission.meta.get("entry_points")
        if declared:
            wanted = {Path(d).as_posix() for d in declared}
            return {rel for rel in files if rel in wanted}
        found: set[str] = set()
        for rel, tree in files.items():
            if Path(rel).name in _ENTRY_BASENAMES or _has_main_guard(tree):
                found.add(rel)
        return found

    def _sup(self, claim: Claim, pointer: str, detail: str) -> ClaimVerdict:
        return ClaimVerdict(
            claim_id=claim.id, verdict=Verdict.SUP, rung="static",
            evidence=(Evidence(kind=EvidenceKind.FILE_LINE, pointer=pointer, detail=detail),),
            rationale=detail,
        )

    def _cem(self, claim: Claim, kind: EvidenceKind, pointer: str, detail: str) -> ClaimVerdict:
        return ClaimVerdict(
            claim_id=claim.id, verdict=Verdict.CEM, rung="static",
            evidence=(Evidence(kind=kind, pointer=pointer, detail=detail),),
            rationale=detail,
        )

    def _inc(self, claim: Claim, detail: str) -> ClaimVerdict:
        return ClaimVerdict(
            claim_id=claim.id, verdict=Verdict.INC, rung="static",
            evidence=(Evidence(kind=EvidenceKind.STATIC, pointer="", detail=detail),),
            rationale=detail,
        )


def _rel(repo: Path, path: Path) -> str:
    return path.relative_to(repo).as_posix()


def _dotted(rel: str) -> str:
    mod = rel[:-3] if rel.endswith(".py") else rel
    mod = mod.replace("/", ".")
    if mod.endswith(".__init__"):
        mod = mod[: -len(".__init__")]
    elif mod == "__init__":
        mod = ""
    return mod


def _analyzable(repo: Path, path: Path) -> bool:
    return not (set(path.relative_to(repo).parts) & _SKIP_DIRS)


def _has_main_guard(tree: ast.Module) -> bool:
    for node in tree.body:
        if isinstance(node, ast.If):
            test = node.test
            if (
                isinstance(test, ast.Compare)
                and isinstance(test.left, ast.Name)
                and test.left.id == "__name__"
            ):
                return True
    return False


def _package_of(rel: str) -> str:
    """The package a module belongs to, for resolving relative imports."""
    dotted = _dotted(rel)
    if rel.endswith("__init__.py"):
        return dotted
    return dotted.rsplit(".", 1)[0] if "." in dotted else ""


def _local_imports(rel: str, tree: ast.Module, rel_by_mod: dict[str, str]) -> set[str]:
    """Repo-internal modules imported by this file, including relative imports and
    ``from pkg import submodule`` (both were dropped before, causing false CEM)."""
    edges: set[str] = set()

    def add(dotted: str) -> None:
        target = _resolve_module(dotted, rel_by_mod)
        if target is not None:
            edges.add(target)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0:
                if node.module:
                    add(node.module)
                    for alias in node.names:
                        add(f"{node.module}.{alias.name}")
            else:
                base = _package_of(rel)
                for _ in range(node.level - 1):
                    base = base.rsplit(".", 1)[0] if "." in base else ""
                prefix = f"{base}." if base else ""
                if node.module:
                    add(f"{prefix}{node.module}")
                    for alias in node.names:
                        add(f"{prefix}{node.module}.{alias.name}")
                else:
                    for alias in node.names:
                        add(f"{prefix}{alias.name}")
    return edges


def _resolve_module(dotted: str, rel_by_mod: dict[str, str]) -> str | None:
    parts = dotted.split(".")
    for i in range(len(parts), 0, -1):
        candidate = ".".join(parts[:i])
        if candidate in rel_by_mod:
            return rel_by_mod[candidate]
    return None


def _bfs(entries: set[str], edges: dict[str, set[str]]) -> set[str]:
    seen = set(entries)
    queue = deque(entries)
    while queue:
        current = queue.popleft()
        for nxt in edges.get(current, set()):
            if nxt not in seen:
                seen.add(nxt)
                queue.append(nxt)
    return seen


def _dep_imports(tree: ast.Module, dep: str) -> list[tuple[int, str]]:
    sites: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == dep or alias.name.startswith(dep + "."):
                    bound = alias.asname or alias.name.split(".")[0]
                    sites.append((node.lineno, bound))
        elif isinstance(node, ast.ImportFrom):
            if node.module and (node.module == dep or node.module.startswith(dep + ".")):
                for alias in node.names:
                    sites.append((node.lineno, alias.asname or alias.name))
            elif node.module:
                for alias in node.names:
                    dotted = f"{node.module}.{alias.name}"
                    if dotted == dep or dotted.startswith(dep + "."):
                        sites.append((node.lineno, alias.asname or alias.name))
    return sites


def _uses(tree: ast.Module, bound: set[str]) -> list[int]:
    lines = [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id in bound
    ]
    return sorted(lines)
