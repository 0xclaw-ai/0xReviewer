from __future__ import annotations

import ast
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Iterable


VALID_VERDICTS = {"sup", "cem", "part", "inc", "n/a"}


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(canonical_json(row) + "\n" for row in rows)
    target.write_text(text, encoding="utf-8")


def write_json(path: str | Path, value: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def dependency_matches(call: str, dependency: str) -> bool:
    def normalise(value: str) -> str:
        value = value.casefold().replace(":", ".").replace("/", ".").replace("#", ".")
        value = re.sub(r"[^a-z0-9_.]+", "", value)
        return re.sub(r"\.+", ".", value).strip(".")

    left = normalise(call)
    right = normalise(dependency)
    if not left or not right:
        return False
    return left == right or left.endswith("." + right) or right.endswith("." + left)


def python_calls(source: str, anchor: str | None = None) -> tuple[set[str], bool]:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return set(), False
    roots: list[ast.AST] = [tree]
    if anchor:
        found = [
            node
            for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == anchor
        ]
        if not found:
            return set(), False
        roots = found
    calls: set[str] = set()
    for root in roots:
        for node in ast.walk(root):
            if not isinstance(node, ast.Call):
                continue
            name = dotted_name(node.func)
            if name:
                calls.add(name)
    return calls, True


def dotted_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = dotted_name(node.value)
        return f"{base}.{node.attr}" if base else node.attr
    return None


def synthesise_analysis_source(case_dir: Path, anchor: str) -> str:
    main = (case_dir / "main.py").read_text(encoding="utf-8")
    context_path = case_dir / "context.txt"
    if not context_path.is_file():
        return main
    context = context_path.read_text(encoding="utf-8", errors="replace")
    marker = re.compile(rf"(?m)^(?:async\s+)?def\s+{re.escape(anchor)}\s*\(")
    matches = list(marker.finditer(context))
    if matches:
        candidate = context[: matches[-1].start()] + "\n" + main
        try:
            ast.parse(candidate)
            return candidate
        except SyntaxError:
            pass
    imports: list[str] = []
    try:
        tree = ast.parse(context)
        lines = context.splitlines()
        for node in tree.body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                imports.extend(lines[node.lineno - 1 : node.end_lineno])
    except SyntaxError:
        imports = [
            line for line in context.splitlines() if re.match(r"^\s*(from\s+\S+\s+import|import\s+)", line)
        ]
    return "\n".join(imports) + "\n\n" + main


def prediction_row(
    *,
    case: dict[str, Any],
    method: str,
    verdict: str,
    reason: str,
    receipt: dict[str, Any],
) -> dict[str, Any]:
    if verdict not in VALID_VERDICTS:
        raise ValueError(f"invalid verdict: {verdict}")
    return {
        "schema_version": "0xreviewer-packaged-checker-prediction-v1",
        "case_id": str(case["case_id"]),
        "benchmark": str(case.get("benchmark") or "final151"),
        "cluster_id": str(case.get("cluster_id") or case.get("native_id") or case["case_id"]),
        "method": method,
        "verdict": verdict,
        "reason": reason,
        "receipt": receipt,
        "input_sha256": str(case.get("input_sha256") or ""),
    }
