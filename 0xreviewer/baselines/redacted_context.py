"""Secret-free structural repository context for external LLM baseline adapters."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import re

from .readonly_agent import ReadOnlyRepoContext
from ..repository_files import repository_files
from ..schema import Submission


_SOURCE_SUFFIXES = {".py", ".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs"}
_JS_SUFFIXES = _SOURCE_SUFFIXES - {".py"}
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
_JS_IMPORT = re.compile(
    r"(?:from\s+|require\s*\(|import\s*\()[\s'\"]*([^'\"\s)]+)",
)
_JS_CALL = re.compile(
    r"(?<![A-Za-z0-9_$])([A-Za-z_$][\w$]*(?:\.[A-Za-z_$][\w$]*){0,4})\s*\(",
)


def build_redacted_repo_context(
    submission: Submission,
    *,
    max_files: int = 80,
    max_total_chars: int = 30000,
) -> ReadOnlyRepoContext:
    """Expose code structure without source lines, comments, literals, or secret values."""
    if not submission.repo_path:
        return ReadOnlyRepoContext(text="", files=(), truncated=False)
    root = Path(submission.repo_path)
    if not root.is_dir():
        return ReadOnlyRepoContext(text="", files=(), truncated=False)

    paths = [
        path
        for path in repository_files(root, skip_dirs=_SKIP_DIRS)
        if path.suffix.lower() in _SOURCE_SUFFIXES or path.name == "package.json"
    ]
    selected = paths[:max_files]
    sections: list[str] = []
    files: list[str] = []
    total = 0
    truncated = len(paths) > len(selected)
    for path in selected:
        rel = path.relative_to(root).as_posix()
        summary = _structural_summary(path)
        section = f"FILE {rel}\n{summary}"
        if total + len(section) > max_total_chars:
            truncated = True
            break
        sections.append(section)
        files.append(rel)
        total += len(section)
    return ReadOnlyRepoContext(
        text="\n\n".join(sections),
        files=tuple(files),
        truncated=truncated,
    )


def _structural_summary(path: Path) -> str:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return "unreadable"
    if path.name == "package.json":
        return _package_summary(text)
    if path.suffix.lower() == ".py":
        return _python_summary(text)
    if path.suffix.lower() in _JS_SUFFIXES:
        return _js_summary(text)
    return "unsupported"


def _package_summary(text: str) -> str:
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return "invalid package manifest"
    if not isinstance(payload, dict):
        return "invalid package manifest"
    dependencies: list[str] = []
    for section in ("dependencies", "devDependencies", "peerDependencies"):
        values = payload.get(section)
        if isinstance(values, dict):
            dependencies.extend(str(key) for key in values)
    scripts = payload.get("scripts")
    script_names = sorted(str(key) for key in scripts) if isinstance(scripts, dict) else []
    return "\n".join(
        (
            f"dependency_names: {', '.join(sorted(set(dependencies))[:160])}",
            f"script_names: {', '.join(script_names[:80])}",
        )
    )


def _python_summary(text: str) -> str:
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return "python_parse_failed"
    imports: set[str] = set()
    calls: set[str] = set()
    definitions: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(item.name for item in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            definitions.add(node.name)
        elif isinstance(node, ast.Call):
            name = _python_name(node.func)
            if name:
                calls.add(name)
    return "\n".join(
        (
            f"imports: {', '.join(sorted(imports)[:160])}",
            f"definitions: {', '.join(sorted(definitions)[:160])}",
            f"calls: {', '.join(sorted(calls)[:240])}",
        )
    )


def _python_name(node: ast.expr) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _python_name(node.value)
        return f"{parent}.{node.attr}" if parent else node.attr
    return ""


def _js_summary(text: str) -> str:
    imports = sorted(set(_JS_IMPORT.findall(text)))[:160]
    calls = sorted(set(_JS_CALL.findall(_strip_js_literals_and_comments(text))))[:240]
    return "\n".join(
        (
            f"imports: {', '.join(imports)}",
            f"calls: {', '.join(calls)}",
        )
    )


def _strip_js_literals_and_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.DOTALL)
    text = re.sub(r"//[^\n]*", " ", text)
    text = re.sub(r"'(?:\\.|[^'\\])*'", "''", text)
    text = re.sub(r'"(?:\\.|[^"\\])*"', '""', text)
    text = re.sub(r"`(?:\\.|[^`\\])*`", "``", text, flags=re.DOTALL)
    return text
