"""Deterministic composition used by the controlled claim-level evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

from .claims.evidence_query import EvidenceQueryAtom
from .eg.evidence_completeness import EvidenceCompleteness, inspect_python_evidence
from .eg.repository_survey import EvidenceLevel, RepositoryEvidenceSurveyor, RepositorySurvey
from .schema import Claim, ClaimVerdict, Evidence, EvidenceKind, Submission, Verdict


@dataclass(frozen=True, slots=True)
class VerificationReceipt:
    """Auditable deterministic state used to produce one atomic verdict."""

    verdict: ClaimVerdict
    completeness: EvidenceCompleteness
    survey: RepositorySurvey | None


def dependency_aliases(dependency: str) -> tuple[str, ...]:
    """Derive conservative lexical aliases without consulting labels."""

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


def quorum_supports(levels: tuple[EvidenceLevel, ...]) -> bool:
    """Equation-5 support rule with weights ``min(level, 2)`` and quorum 2/3."""

    if not levels:
        return False
    support_units = sum(min(int(level), 2) for level in levels)
    return 3 * support_units >= 2 * (2 * len(levels))


def verify_claim(
    submission: Submission,
    claim: Claim,
    *,
    atoms: tuple[EvidenceQueryAtom, ...] | None = None,
    artifact: str | None = None,
    scope: str | None = None,
) -> VerificationReceipt:
    """Verify a claim while failing closed on incomplete target or route recovery.

    Query atoms are search vocabulary only. The verdict depends exclusively on the
    deterministic completeness result and repository observations.
    """

    rel_artifact = artifact or _declared_artifact(submission)
    source = _read_artifact(submission, rel_artifact)
    declared_scope = scope if scope is not None else submission.meta.get("evidence_scope")
    completeness = inspect_python_evidence(
        source,
        claim.demo_anchor,
        scope=declared_scope,
        pointer=rel_artifact or "",
    )
    if not completeness.complete:
        verdict = _claim_verdict(
            claim,
            Verdict.INC,
            completeness.pointer,
            completeness.reason_code,
        )
        return VerificationReceipt(verdict, completeness, None)

    query_atoms = atoms or (
        EvidenceQueryAtom(
            name=claim.dependency,
            aliases=dependency_aliases(claim.dependency),
        ),
    )
    survey = RepositoryEvidenceSurveyor().survey(submission, query_atoms, claim=claim)
    route_complete = bool(
        rel_artifact
        and rel_artifact.replace("\\", "/") in survey.entry_files
        and len(survey.atoms) == len(query_atoms)
    )
    if not route_complete:
        verdict = _claim_verdict(
            claim,
            Verdict.INC,
            completeness.pointer,
            "evidence_completeness_route_incomplete",
        )
        return VerificationReceipt(verdict, completeness, survey)

    levels = tuple(atom.level for atom in survey.atoms)
    invoked = tuple(atom for atom in survey.atoms if atom.level >= EvidenceLevel.REPO_INVOKED)
    pointer = next(
        (atom.best.pointer for atom in invoked if atom.best is not None),
        completeness.pointer,
    )
    if not invoked:
        verdict = _claim_verdict(
            claim,
            Verdict.CEM,
            pointer,
            "complete_bound_target_lacks_deterministic_invocation",
        )
    elif (
        not quorum_supports(levels)
        or any(atom.non_production_only for atom in invoked)
        or bool(survey.contribution_defects)
    ):
        verdict = _claim_verdict(
            claim,
            Verdict.PART,
            pointer,
            "invocation_support_is_partial_or_non_production",
        )
    else:
        verdict = _claim_verdict(
            claim,
            Verdict.SUP,
            pointer,
            "deterministic_invocation_evidence_in_complete_artifact",
        )
    return VerificationReceipt(verdict, completeness, survey)


def _declared_artifact(submission: Submission) -> str | None:
    entries = submission.meta.get("entry_points")
    if isinstance(entries, (list, tuple)) and len(entries) == 1:
        return str(entries[0]).replace("\\", "/")
    return None


def _read_artifact(submission: Submission, rel_artifact: str | None) -> str | None:
    if not submission.repo_path or not rel_artifact:
        return None
    root = Path(submission.repo_path).resolve()
    candidate = (root / rel_artifact).resolve()
    if root not in candidate.parents:
        return None
    try:
        return candidate.read_text(encoding="utf-8")
    except OSError:
        return None


def _claim_verdict(
    claim: Claim,
    verdict: Verdict,
    pointer: str,
    reason: str,
) -> ClaimVerdict:
    return ClaimVerdict(
        claim_id=claim.id,
        verdict=verdict,
        rung="static",
        evidence=(Evidence(kind=EvidenceKind.ATOMIC, pointer=pointer, detail=reason),),
        rationale=reason,
    )
