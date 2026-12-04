"""Shared deterministic utilities for the external benchmark adapters."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import re
import textwrap
from typing import Any, Iterable


RUN_ID = "external-cem-3bench-v1"
PROTOCOL_ID = "repoexec-deveval-appworld-atomic-48-v1"
SAMPLE_SIZE = 48
FORBIDDEN_INPUT_FIELDS = {
    "expected",
    "gold",
    "gold_label",
    "gold_verdict",
    "human_verdict",
    "label",
    "verdict",
}

_CODE_BLOCK = re.compile(r"```python\s*\r?\n(?P<code>.*?)```", flags=re.DOTALL | re.IGNORECASE)
_PRIVATE_KEY_BLOCK = re.compile(
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----",
    flags=re.DOTALL,
)
_SECRET_ASSIGNMENT = re.compile(
    r"(?im)(?P<prefix>\b(?:api[_-]?key|access[_-]?token|auth[_-]?token|client[_-]?secret|"
    r"password|private[_-]?key)\b\s*[:=]\s*)(?P<quote>['\"])(?P<value>[^'\"\r\n]+)(?P=quote)"
)
_SECRET_TOKEN = re.compile(
    r"(?i)\b(?:sk-[A-Za-z0-9_-]{16,}|gh[opsu]_[A-Za-z0-9]{20,}|"
    r"Bearer\s+[A-Za-z0-9._~-]{20,}|eyJ[A-Za-z0-9._~-]{30,})\b"
)


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_text(value: str) -> str:
    return sha256_bytes(value.encode("utf-8"))


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def original_layout(relative: str) -> str:
    """Name a release path as the pre-release receipts name it (``src/`` package)."""
    prefix = "0xreviewer/"
    return "src/" + relative[len(prefix):] if relative.startswith(prefix) else relative


def frozen_file_sha256(repo: str | Path, relative: str) -> str:
    """Return the SHA-256 that receipts sealed before the public release bind.

    ``relative`` uses the pre-release layout. The release renamed the package directory
    ``src/`` to ``0xreviewer/`` and rewrote imports, so code files no longer have the
    bytes the receipts bound; ``provenance/normalization_manifest.json`` records each
    code file's original and release hash. A code file that still has its release hash
    reports its original hash, so the receipts keep verifying; an edited file reports
    its current hash and fails them. Data files are hashed as they are, because the
    release updated every reference to them.
    """
    root = Path(repo)
    manifest = read_json(root / "provenance" / "normalization_manifest.json")
    for entry in manifest["files"]:
        if entry["kind"] == "code" and entry["original_path"] == relative:
            current = sha256_file(root / entry["release_path"])
            return entry["original_sha256"] if current == entry["release_sha256"] else current
    return sha256_file(root / relative)


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def write_json(path: str | Path, value: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        "".join(canonical_json(row) + "\n" for row in rows),
        encoding="utf-8",
        newline="\n",
    )


def case_id(benchmark: str, native_id: str, dependency: str) -> str:
    digest = sha256_text(f"{benchmark}|{native_id}|{dependency}")
    return f"{benchmark}-{digest[:20]}"


def selection_key(benchmark: str, native_id: str, dependency: str) -> str:
    return sha256_text(f"{benchmark}|{native_id}|{dependency}")


def opaque_id(value: str) -> str:
    return sha256_text(value)


def validate_label_free(row: dict[str, Any]) -> None:
    def walk(value: Any, location: str) -> None:
        if isinstance(value, dict):
            overlap = FORBIDDEN_INPUT_FIELDS & set(value)
            if overlap:
                raise ValueError(
                    f"label-free input contains forbidden fields at {location}: "
                    f"{sorted(overlap)}"
                )
            for key, child in value.items():
                walk(child, f"{location}.{key}")
        elif isinstance(value, (list, tuple)):
            for index, child in enumerate(value):
                walk(child, f"{location}[{index}]")

    walk(row, "$")


def extract_python_function(source: str, name: str) -> str | None:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    matches = [
        node
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name
    ]
    if not matches:
        return None
    node = matches[-1]
    segment = ast.get_source_segment(source, node)
    if segment is not None:
        return textwrap.dedent(segment).strip() + "\n"
    lines = source.splitlines()
    end = getattr(node, "end_lineno", node.lineno)
    return textwrap.dedent("\n".join(lines[node.lineno - 1 : end])).strip() + "\n"


def build_deveval_function(input_code: str, completion: str, function_name: str) -> str | None:
    full = extract_python_function(completion, function_name)
    if full is not None:
        return full
    signature = None
    for line in input_code.splitlines():
        stripped = line.strip()
        if stripped.startswith(("def ", "async def ")):
            signature = stripped
            break
    if signature is None:
        return None
    body = textwrap.dedent(completion).strip("\n")
    if not body:
        body = "pass"
    source = f"{signature}\n{textwrap.indent(body, '    ')}\n"
    try:
        ast.parse(source)
    except SyntaxError:
        return None
    return source


def python_call_names(source: str) -> set[str] | None:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    names: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        value = dotted_name(node.func)
        if value:
            names.add(value)
    return names


def dotted_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        prefix = dotted_name(node.value)
        return f"{prefix}.{node.attr}" if prefix else node.attr
    return None


def dependency_aliases(dependency: str) -> tuple[str, ...]:
    normalized = dependency.strip()
    parts = [part for part in re.split(r"[.:/]+", normalized) if part]
    values = [normalized]
    if len(parts) >= 2:
        values.append(".".join(parts[-2:]))
    if parts:
        values.append(parts[-1])
    output: list[str] = []
    for value in values:
        if value and value.casefold() not in {item.casefold() for item in output}:
            output.append(value)
    return tuple(output)


def calls_dependency(source: str, dependency: str) -> bool | None:
    calls = python_call_names(source)
    if calls is None:
        return None
    aliases = dependency_aliases(dependency)
    for call in calls:
        folded = call.casefold()
        for alias in aliases:
            candidate = alias.casefold()
            if folded == candidate or folded.endswith("." + candidate):
                return True
    return False


def repoexec_reference_dependencies(
    prompt: str,
    reference_function: str,
    entry_point: str,
) -> tuple[str, ...]:
    """Recover direct callable dependencies supplied by RepoExec context.

    This deliberately excludes builtins and method calls rooted in local parameters. It is
    independent from the 0xReviewer repository survey used at prediction time.
    """

    try:
        prompt_tree = ast.parse(prompt)
    except SyntaxError:
        return ()
    symbols: set[str] = set()
    for node in prompt_tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.name != entry_point:
                symbols.add(node.name)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if isinstance(target, ast.Name):
                    symbols.add(target.id)
        elif isinstance(node, ast.Import):
            symbols.update(alias.asname or alias.name.split(".", 1)[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            symbols.update(alias.asname or alias.name for alias in node.names)
    calls = python_call_names(reference_function)
    if calls is None:
        return ()
    dependencies: set[str] = set()
    for call in calls:
        root = call.split(".", 1)[0]
        tail = call.rsplit(".", 1)[-1]
        if root in symbols or tail in symbols:
            dependencies.add(call)
    return tuple(sorted(dependencies))


def extract_python_blocks(markdown: str) -> str:
    blocks = [match.group("code").strip() for match in _CODE_BLOCK.finditer(markdown)]
    source = "\n\n".join(blocks).strip()
    return sanitize_text(source) + ("\n" if source else "")


def sanitize_text(text: str) -> str:
    sanitized = _PRIVATE_KEY_BLOCK.sub("[REDACTED PRIVATE KEY]", text)
    sanitized = _SECRET_ASSIGNMENT.sub(
        lambda match: (
            f"{match.group('prefix')}{match.group('quote')}[REDACTED]{match.group('quote')}"
        ),
        sanitized,
    )
    return _SECRET_TOKEN.sub("[REDACTED TOKEN]", sanitized)


def artifact_hash(repo_dir: Path) -> str:
    rows: list[tuple[str, str]] = []
    for path in sorted(item for item in repo_dir.rglob("*") if item.is_file()):
        rows.append((path.relative_to(repo_dir).as_posix(), sha256_file(path)))
    return canonical_sha256(rows)
