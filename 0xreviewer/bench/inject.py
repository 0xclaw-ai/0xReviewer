"""Controlled CEM defect injection via guarded AST transforms.

The labels produced here are known by construction.  No detector is consulted while
creating a variant, which keeps benchmark gold independent from the system under test.
"""

from __future__ import annotations

import ast

from ..eg.static import _dep_imports

STATIC_DEFECTS: tuple[str, ...] = ("dead_import", "absent")
MISS_DEFECTS: tuple[str, ...] = ("hardcoded_output",)
DEFECTS: tuple[str, ...] = STATIC_DEFECTS + MISS_DEFECTS
_INJECTED_VALUE = "__cem_injected__"
_HARDCODED_VALUE = "__cem_hardcoded__"


def inject(files: dict[str, str], dep: str, defect: str) -> dict[str, str]:
    """Return a guarded defect variant of an honestly dependency-using repository."""

    if defect not in DEFECTS:
        raise ValueError(f"unknown defect {defect!r}; expected one of {DEFECTS}")
    if defect == "hardcoded_output":
        return _inject_hardcoded(files, dep)

    drop_import = defect == "absent"
    out: dict[str, str] = {}
    total_neutralized = 0
    imports_removed = 0
    star_seen = False
    for rel, src in files.items():
        tree = ast.parse(src)
        bound = {name for _, name in _dep_imports(tree, dep)}
        if not bound:
            out[rel] = src
            continue
        star_seen = star_seen or "*" in bound
        transformer = _DefectTransformer(dep, bound - {"*"}, drop_import)
        transformed = transformer.visit(tree)
        ast.fix_missing_locations(transformed)
        result = ast.unparse(transformed)
        try:
            ast.parse(result)
        except SyntaxError as exc:
            raise ValueError(f"injection produced invalid source for {rel!r}: {exc}") from exc
        out[rel] = result
        total_neutralized += transformer.neutralized
        imports_removed += transformer.imports_removed

    if defect == "dead_import":
        if star_seen:
            raise ValueError(
                f"cannot dead-import {dep!r}: a star import is present and its use is not "
                "statically neutralizable"
            )
        if total_neutralized == 0:
            raise ValueError(f"cannot construct dead_import for {dep!r}: found no use to neutralize")
    elif imports_removed == 0:
        raise ValueError(f"cannot construct absent for {dep!r}: found no import to remove")
    return out


class _DefectTransformer(ast.NodeTransformer):
    def __init__(self, dep: str, bound: set[str], drop_import: bool) -> None:
        self._dep = dep
        self._bound = bound
        self._drop_import = drop_import
        self.neutralized = 0
        self.imports_removed = 0

    def _uses_dep(self, node: ast.AST) -> bool:
        return any(
            isinstance(item, ast.Name)
            and item.id in self._bound
            and isinstance(item.ctx, ast.Load)
            for item in ast.walk(node)
        )

    def visit_Import(self, node: ast.Import) -> ast.AST | None:
        if not self._drop_import:
            return node
        kept = [
            alias
            for alias in node.names
            if not (alias.name == self._dep or alias.name.startswith(self._dep + "."))
        ]
        self.imports_removed += len(node.names) - len(kept)
        if not kept:
            return None
        node.names = kept
        return node

    def visit_ImportFrom(self, node: ast.ImportFrom) -> ast.AST | None:
        if not self._drop_import:
            return node
        if node.module and (node.module == self._dep or node.module.startswith(self._dep + ".")):
            self.imports_removed += 1
            return None
        return node

    def visit_Call(self, node: ast.Call) -> ast.AST:
        if self._uses_dep(node):
            self.neutralized += 1
            return ast.copy_location(ast.Constant(value=_INJECTED_VALUE), node)
        self.generic_visit(node)
        return node

    def visit_Attribute(self, node: ast.Attribute) -> ast.AST:
        if (
            isinstance(node.value, ast.Name)
            and node.value.id in self._bound
            and isinstance(node.ctx, ast.Load)
        ):
            self.neutralized += 1
            return ast.copy_location(ast.Constant(value=_INJECTED_VALUE), node)
        self.generic_visit(node)
        return node

    def visit_Name(self, node: ast.Name) -> ast.AST:
        if node.id in self._bound and isinstance(node.ctx, ast.Load):
            self.neutralized += 1
            return ast.copy_location(ast.Constant(value=_INJECTED_VALUE), node)
        return node


def _inject_hardcoded(files: dict[str, str], dep: str) -> dict[str, str]:
    """Keep a dependency expression as a side effect but replace its produced value."""

    out: dict[str, str] = {}
    rewritten_total = 0
    for rel, src in files.items():
        tree = ast.parse(src)
        bound = {name for _, name in _dep_imports(tree, dep)}
        if not bound:
            out[rel] = src
            continue
        transformer = _HardcodeTransformer(bound)
        transformed = transformer.visit(tree)
        ast.fix_missing_locations(transformed)
        result = ast.unparse(transformed)
        try:
            ast.parse(result)
        except SyntaxError as exc:
            raise ValueError(f"injection produced invalid source for {rel!r}: {exc}") from exc
        out[rel] = result
        rewritten_total += transformer.rewritten
    if rewritten_total == 0:
        raise ValueError(
            f"cannot construct hardcoded_output for {dep!r}: no result of it is returned or assigned"
        )
    return out


class _HardcodeTransformer(ast.NodeTransformer):
    def __init__(self, bound: set[str]) -> None:
        self._bound = bound
        self.rewritten = 0

    def _uses_dep(self, node: ast.AST) -> bool:
        return any(
            isinstance(item, ast.Name)
            and item.id in self._bound
            and isinstance(item.ctx, ast.Load)
            for item in ast.walk(node)
        )

    def visit_Return(self, node: ast.Return) -> ast.AST | list[ast.AST]:
        if node.value is not None and self._uses_dep(node.value):
            self.rewritten += 1
            call = ast.copy_location(ast.Expr(value=node.value), node)
            result = ast.copy_location(
                ast.Return(value=ast.Constant(value=_HARDCODED_VALUE)), node
            )
            return [call, result]
        return node

    def visit_Assign(self, node: ast.Assign) -> ast.AST | list[ast.AST]:
        if self._uses_dep(node.value):
            self.rewritten += 1
            call = ast.copy_location(ast.Expr(value=node.value), node)
            assign = ast.copy_location(
                ast.Assign(
                    targets=node.targets,
                    value=ast.Constant(value=_HARDCODED_VALUE),
                ),
                node,
            )
            return [call, assign]
        return node
