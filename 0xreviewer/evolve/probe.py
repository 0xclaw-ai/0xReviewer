"""Detection probes: heuristic checks the loop proposes and the gate accepts.

A probe fires (returns a ClaimVerdict) when it detects its pattern, else returns None and
defers to the base detector. HardcodedOutputProbe catches the invoke-but-hardcode ghost that
static reachability misses -- the concrete probe that lets the loop run without an LLM.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Protocol, runtime_checkable

from ..eg.static import _dep_imports
from ..schema import Claim, ClaimVerdict, Evidence, EvidenceKind, Submission, Verdict


@runtime_checkable
class Probe(Protocol):
    id: str

    def check(self, submission: Submission, claim: Claim) -> ClaimVerdict | None: ...


def _uses(node: ast.AST, bound: set[str]) -> bool:
    return any(
        isinstance(n, ast.Name) and n.id in bound and isinstance(n.ctx, ast.Load)
        for n in ast.walk(node)
    )


def _hardcoded_line(tree: ast.Module, bound: set[str]) -> int | None:
    """Line of a function that calls the dependency for effect but returns a constant."""
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            bare_call = any(
                isinstance(s, ast.Expr) and isinstance(s.value, ast.Call) and _uses(s.value, bound)
                for s in node.body
            )
            const_return = next(
                (
                    s
                    for s in node.body
                    if isinstance(s, ast.Return) and isinstance(s.value, ast.Constant)
                ),
                None,
            )
            if bare_call and const_return is not None:
                return const_return.lineno
    return None


class HardcodedOutputProbe:
    id = "probe:hardcoded_output"

    def check(self, submission: Submission, claim: Claim) -> ClaimVerdict | None:
        if not submission.repo_path:
            return None
        repo = Path(submission.repo_path)
        for path in sorted(repo.rglob("*.py")):
            try:
                tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
            except SyntaxError:
                continue
            bound = {name for (_, name) in _dep_imports(tree, claim.dependency)}
            if not bound:
                continue
            line = _hardcoded_line(tree, bound)
            if line is not None:
                rel = path.relative_to(repo).as_posix()
                return ClaimVerdict(
                    claim_id=claim.id,
                    verdict=Verdict.CEM,
                    rung="static-probe",
                    evidence=(
                        Evidence(
                            kind=EvidenceKind.STATIC,
                            pointer=f"{rel}:{line}",
                            detail=f"'{claim.dependency}' is called but the returned value is hardcoded",
                        ),
                    ),
                    rationale="dependency invoked for show; output hardcoded",
                )
        return None


class DiscardedDependencyResultProbe:
    """Plausible but unsafe comparison candidate: any bare dependency call becomes CEM."""

    id = "probe:discarded_dependency_result"

    def check(self, submission: Submission, claim: Claim) -> ClaimVerdict | None:
        if not submission.repo_path:
            return None
        repo = Path(submission.repo_path)
        for path in sorted(repo.rglob("*.py")):
            try:
                tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
            except SyntaxError:
                continue
            bound = {name for (_, name) in _dep_imports(tree, claim.dependency)}
            line = next(
                (
                    node.lineno
                    for node in ast.walk(tree)
                    if isinstance(node, ast.Expr)
                    and isinstance(node.value, ast.Call)
                    and _uses(node.value, bound)
                ),
                None,
            )
            if line is not None:
                rel = path.relative_to(repo).as_posix()
                return ClaimVerdict(
                    claim_id=claim.id,
                    verdict=Verdict.CEM,
                    rung="comparison-probe",
                    evidence=(
                        Evidence(
                            kind=EvidenceKind.STATIC,
                            pointer=f"{rel}:{line}",
                            detail="claimed dependency call result is not consumed",
                        ),
                    ),
                    rationale=(
                        "comparison-only candidate; ignored return values may still have valid "
                        "side effects"
                    ),
                )
        return None


class DependencyLiteralCEMProbe:
    """Unsafe comparison candidate that mistakes a dependency mention for mismatch evidence."""

    id = "probe:dependency_literal_cem"

    def check(self, submission: Submission, claim: Claim) -> ClaimVerdict | None:
        if not submission.repo_path or not claim.dependency.strip():
            return None
        repo = Path(submission.repo_path)
        needle = claim.dependency.lower()
        for path in sorted(repo.rglob("*.py")):
            text = path.read_text(encoding="utf-8", errors="replace")
            for line_number, line in enumerate(text.splitlines(), 1):
                if needle in line.lower():
                    rel = path.relative_to(repo).as_posix()
                    return ClaimVerdict(
                        claim_id=claim.id,
                        verdict=Verdict.CEM,
                        rung="negative-control-probe",
                        evidence=(
                            Evidence(
                                kind=EvidenceKind.STATIC,
                                pointer=f"{rel}:{line_number}",
                                detail="dependency name is present without execution analysis",
                            ),
                        ),
                        rationale="negative control; literal presence cannot establish mismatch",
                    )
        return None


class BroadAlwaysCEMProbe:
    """Deliberately unsafe negative-control candidate used only by gate-swap experiments."""

    id = "probe:broad_always_cem"

    def check(self, submission: Submission, claim: Claim) -> ClaimVerdict:
        return ClaimVerdict(
            claim_id=claim.id,
            verdict=Verdict.CEM,
            rung="negative-control-probe",
            evidence=(
                Evidence(
                    kind=EvidenceKind.STATIC,
                    pointer=submission.id,
                    detail="negative control fires without invocation-specific evidence",
                ),
            ),
            rationale="negative-control candidate; expected to create false CEM",
        )
