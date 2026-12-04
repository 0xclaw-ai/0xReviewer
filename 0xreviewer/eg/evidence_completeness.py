"""Deterministic completeness checks for bounded Python evidence artifacts.

Absence of an invocation can establish CEM only when the artifact that is
supposed to contain the demonstrated action was actually recovered.  A
non-empty, parseable file is not enough: comments and unrelated definitions
must fail closed instead of authorizing a negative verdict.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from enum import Enum
import re


_QUALIFIED_IDENTIFIER = re.compile(
    r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*"
)


class EvidenceScope(str, Enum):
    """The unit whose recovery authorizes deterministic evidence."""

    CALLABLE = "callable"
    MODULE = "module"


class CompletenessStatus(str, Enum):
    """Label-free outcome of binding an evidence artifact to its target."""

    COMPLETE = "complete"
    SOURCE_UNAVAILABLE = "source_unavailable"
    SOURCE_EMPTY = "source_empty"
    SOURCE_UNPARSABLE = "source_unparsable"
    SCOPE_UNSUPPORTED = "scope_unsupported"
    ANCHOR_MISSING = "anchor_missing"
    TARGET_MISSING = "target_missing"
    TARGET_AMBIGUOUS = "target_ambiguous"
    MODULE_EMPTY = "module_empty"


@dataclass(frozen=True, slots=True)
class EvidenceCompleteness:
    """Auditable result of one target-recovery check."""

    status: CompletenessStatus
    scope: EvidenceScope | None
    anchor: str | None
    pointer: str = ""
    candidates: tuple[str, ...] = ()

    @property
    def complete(self) -> bool:
        return self.status is CompletenessStatus.COMPLETE

    @property
    def reason_code(self) -> str:
        return f"evidence_completeness_{self.status.value}"


def inspect_python_evidence(
    source: str | None,
    demo_anchor: str | None,
    *,
    scope: str | EvidenceScope | None = None,
    pointer: str = "main.py",
) -> EvidenceCompleteness:
    """Bind a Python artifact to a callable or explicitly declared module scope.

    When no scope is supplied, only a syntactically qualified callable anchor
    is inferred.  Module/trajectory scope must be explicit; prose must never
    silently turn an arbitrary parseable file into complete negative evidence.
    """

    if source is None:
        return EvidenceCompleteness(
            status=CompletenessStatus.SOURCE_UNAVAILABLE,
            scope=_coerce_scope(scope),
            anchor=_clean_anchor(demo_anchor),
            pointer=pointer,
        )
    if not source.strip():
        return EvidenceCompleteness(
            status=CompletenessStatus.SOURCE_EMPTY,
            scope=_coerce_scope(scope),
            anchor=_clean_anchor(demo_anchor),
            pointer=pointer,
        )
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return EvidenceCompleteness(
            status=CompletenessStatus.SOURCE_UNPARSABLE,
            scope=_coerce_scope(scope),
            anchor=_clean_anchor(demo_anchor),
            pointer=pointer,
        )

    anchor = _clean_anchor(demo_anchor)
    resolved_scope = _coerce_scope(scope)
    if scope is not None and resolved_scope is None:
        return EvidenceCompleteness(
            status=CompletenessStatus.SCOPE_UNSUPPORTED,
            scope=None,
            anchor=anchor,
            pointer=pointer,
        )
    if resolved_scope is None:
        if anchor and _QUALIFIED_IDENTIFIER.fullmatch(anchor):
            resolved_scope = EvidenceScope.CALLABLE
        else:
            return EvidenceCompleteness(
                status=CompletenessStatus.SCOPE_UNSUPPORTED,
                scope=None,
                anchor=anchor,
                pointer=pointer,
            )

    if resolved_scope is EvidenceScope.MODULE:
        if not tree.body:
            return EvidenceCompleteness(
                status=CompletenessStatus.MODULE_EMPTY,
                scope=resolved_scope,
                anchor=anchor,
                pointer=pointer,
            )
        return EvidenceCompleteness(
            status=CompletenessStatus.COMPLETE,
            scope=resolved_scope,
            anchor=anchor,
            pointer=pointer,
        )

    if not anchor or not _QUALIFIED_IDENTIFIER.fullmatch(anchor):
        return EvidenceCompleteness(
            status=CompletenessStatus.ANCHOR_MISSING,
            scope=resolved_scope,
            anchor=anchor,
            pointer=pointer,
        )
    definitions = _callable_definitions(tree)
    matches = tuple(
        (qualified, line)
        for qualified, line in definitions
        if qualified == anchor
        or qualified.endswith("." + anchor)
        or (len(anchor.split(".")) == 1 and qualified.rsplit(".", 1)[-1] == anchor)
    )
    if not matches:
        return EvidenceCompleteness(
            status=CompletenessStatus.TARGET_MISSING,
            scope=resolved_scope,
            anchor=anchor,
            pointer=pointer,
        )
    if len(matches) != 1:
        return EvidenceCompleteness(
            status=CompletenessStatus.TARGET_AMBIGUOUS,
            scope=resolved_scope,
            anchor=anchor,
            pointer=pointer,
            candidates=tuple(name for name, _line in matches),
        )
    qualified, line = matches[0]
    return EvidenceCompleteness(
        status=CompletenessStatus.COMPLETE,
        scope=resolved_scope,
        anchor=anchor,
        pointer=f"{pointer}:{line}",
        candidates=(qualified,),
    )


def _coerce_scope(value: str | EvidenceScope | None) -> EvidenceScope | None:
    if isinstance(value, EvidenceScope):
        return value
    if value is None:
        return None
    try:
        return EvidenceScope(str(value).strip().casefold())
    except ValueError:
        return None


def _clean_anchor(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip()
    return cleaned or None


def _callable_definitions(tree: ast.AST) -> tuple[tuple[str, int], ...]:
    definitions: list[tuple[str, int]] = []

    class Visitor(ast.NodeVisitor):
        def __init__(self) -> None:
            self.stack: list[str] = []

        def visit_ClassDef(self, node: ast.ClassDef) -> None:
            self.stack.append(node.name)
            self.generic_visit(node)
            self.stack.pop()

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            self._visit_callable(node)

        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
            self._visit_callable(node)

        def _visit_callable(
            self,
            node: ast.FunctionDef | ast.AsyncFunctionDef,
        ) -> None:
            qualified = ".".join((*self.stack, node.name))
            definitions.append((qualified, node.lineno))
            self.stack.append(node.name)
            self.generic_visit(node)
            self.stack.pop()

    Visitor().visit(tree)
    return tuple(definitions)
