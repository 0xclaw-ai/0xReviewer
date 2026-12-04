"""LLM-planned, deterministically validated repository-evidence reviewer."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from dataclasses import replace
import json
from pathlib import Path
import re

from .autonomous_dynamic import (
    AutonomousDynamicBaseline,
    DynamicAtomAggregation,
    DynamicClaimAggregation,
)
from .dependencies import dependency_candidate_groups
from .base import Baseline
from .eg_router import EGRouterBaseline
from ..claims.evidence_query import EvidenceQueryPlanner
from ..eg.repository_survey import AtomEvidence, EvidenceLevel, RepositoryEvidenceSurveyor
from ..harness.backends import LLMBackend
from ..schema import Claim, ClaimVerdict, Evidence, EvidenceKind, Submission, Verdict


_PROMPT_PATH = Path(__file__).parents[1] / "claims" / "prompts" / "evidence_query.txt"
_REFINE_PROMPT_PATH = (
    Path(__file__).parents[1] / "claims" / "prompts" / "evidence_query_refine.txt"
)


@dataclass(frozen=True, slots=True)
class EvidenceSurveyPolicy:
    """Versioned aggregation policy frozen after the dev-35 diagnostic.

    Integer score units avoid floating-point boundary behavior: invocation is worth two units,
    literal presence one unit, and missing evidence zero units. The quorum is then applied to the
    maximum two units per atom. These values were selected after inspecting development results,
    so the policy must be carried unchanged to a future held-out and must not be described as a
    held-out-tuned or publication-ready result.
    """

    policy_id: str
    invocation_units: int
    literal_presence_units: int
    missing_units: int
    max_units_per_atom: int
    support_quorum_numerator: int
    support_quorum_denominator: int
    frozen_on: str
    selection_source: str
    publication_role: str = "development_diagnostic_then_frozen_transfer"

    def __post_init__(self) -> None:
        if not self.policy_id.strip():
            raise ValueError("evidence-survey policy_id must not be empty")
        if self.max_units_per_atom <= 0:
            raise ValueError("max_units_per_atom must be positive")
        if not 0 <= self.missing_units <= self.literal_presence_units <= self.invocation_units:
            raise ValueError("evidence weights must be ordered missing <= presence <= invocation")
        if self.invocation_units != self.max_units_per_atom:
            raise ValueError("invocation_units must equal max_units_per_atom")
        if not 0 < self.support_quorum_numerator <= self.support_quorum_denominator:
            raise ValueError("support quorum must be in (0, 1]")

    def supports(self, *, invoked: int, present: int, missing: int) -> bool:
        atom_count = invoked + present + missing
        if atom_count <= 0:
            return False
        score = (
            invoked * self.invocation_units
            + present * self.literal_presence_units
            + missing * self.missing_units
        )
        return (
            score * self.support_quorum_denominator
            >= self.max_units_per_atom * atom_count * self.support_quorum_numerator
        )

    def manifest(self) -> dict[str, object]:
        payload = asdict(self)
        payload.update(
            {
                "invocation_weight": self.invocation_units / self.max_units_per_atom,
                "literal_presence_weight": (
                    self.literal_presence_units / self.max_units_per_atom
                ),
                "missing_weight": self.missing_units / self.max_units_per_atom,
                "support_quorum": (
                    f"{self.support_quorum_numerator}/{self.support_quorum_denominator}"
                ),
            }
        )
        return payload


DEV35_FROZEN_POLICY_V1 = EvidenceSurveyPolicy(
    policy_id="evidence-survey-dev35-frozen-v1",
    invocation_units=2,
    literal_presence_units=1,
    missing_units=0,
    max_units_per_atom=2,
    support_quorum_numerator=2,
    support_quorum_denominator=3,
    frozen_on="2026-07-22",
    selection_source="posthoc_dev35_v9",
)


class EvidenceSurveyBaseline(Baseline):
    """Use an LLM for vocabulary only and deterministic code facts for every verdict."""

    id = "eg_evidence_survey"

    def __init__(
        self,
        backend: LLMBackend,
        *,
        router: EGRouterBaseline | None = None,
        dynamic: AutonomousDynamicBaseline | None = None,
        planner: EvidenceQueryPlanner | None = None,
        surveyor: RepositoryEvidenceSurveyor | None = None,
    ) -> None:
        super().__init__(backend)
        self._dynamic = dynamic
        self._router = router or EGRouterBaseline(autonomous_dynamic=dynamic)
        self._planner = planner or EvidenceQueryPlanner(backend)
        self._surveyor = surveyor or RepositoryEvidenceSurveyor()
        self.prompt_template = "\n".join(
            (
                _PROMPT_PATH.read_text(encoding="utf-8"),
                _REFINE_PROMPT_PATH.read_text(encoding="utf-8"),
            )
        )

    @property
    def backbone_id(self) -> str:
        dynamic = (
            f"+dynamic:{self._dynamic.backbone_id}"
            if self._dynamic is not None
            else ""
        )
        return (
            f"eg:evidence-survey-v3+policy:{DEV35_FROZEN_POLICY_V1.policy_id}"
            f"{dynamic}+planner:{self.backend.id}"
        )

    def judge(self, submission: Submission, claim: Claim) -> ClaimVerdict:
        routed = self._router.judge(submission, claim)
        receipt = self._planner.plan(submission, claim)
        survey = self._surveyor.survey(submission, receipt.atoms, claim=claim)
        dynamic_aggregation = (
            self._dynamic.aggregation(submission, claim)
            if self._dynamic is not None
            else None
        )
        effective_atoms, dynamic_merge = _merge_dynamic_atoms(
            survey.atoms,
            dynamic_aggregation,
        )
        survey_verdict = _survey_verdict(
            effective_atoms,
            has_contribution_defect=bool(survey.contribution_defects),
            has_partial_gap=bool(survey.partial_gaps) or dynamic_merge["partial"],
        )
        verdict = _combine(routed.verdict, survey_verdict, effective_atoms)
        verdict = _cap_at_dynamic_partial(verdict, dynamic_aggregation)
        detail = (
            f"planner={receipt.planner_id}; prompt_sha256={receipt.prompt_sha256}; "
            f"response_sha256={receipt.response_sha256}; "
            f"refinement_prompt_sha256={receipt.refinement_prompt_sha256}; "
            f"refinement_response_sha256={receipt.refinement_response_sha256}; "
            f"dynamic_merge={json.dumps(dynamic_merge, sort_keys=True)}; "
            f"{survey.diagnostic()}"
        )
        rationale = {
            Verdict.SUP: "all resolved claim atoms have deterministic invocation evidence on an application path",
            Verdict.PART: "deterministic repository evidence supports only part of the composite claim or lacks a resolved path",
            Verdict.CEM: routed.rationale or "deterministic execution evidence establishes a mismatch",
            Verdict.INC: "no sufficiently resolved deterministic repository evidence",
        }[verdict]
        return ClaimVerdict(
            claim_id=claim.id,
            verdict=verdict,
            rung="evidence-survey",
            evidence=(
                *routed.evidence,
                Evidence(
                    kind=EvidenceKind.STATIC,
                    pointer="evidence_query_receipt",
                    detail=detail,
                ),
            ),
            rationale=rationale,
        )


def _survey_verdict(
    atoms: tuple[AtomEvidence, ...],
    *,
    has_contribution_defect: bool = False,
    has_partial_gap: bool = False,
    policy: EvidenceSurveyPolicy = DEV35_FROZEN_POLICY_V1,
) -> Verdict:
    if not atoms:
        return Verdict.INC
    levels = tuple(atom.level for atom in atoms)
    invoked = sum(level >= EvidenceLevel.REPO_INVOKED for level in levels)
    if has_contribution_defect and invoked:
        return Verdict.CEM
    if (has_partial_gap or any(atom.non_production_only for atom in atoms)) and invoked:
        return Verdict.PART
    present = sum(level is EvidenceLevel.PRESENT for level in levels)
    missing = sum(level is EvidenceLevel.MISSING for level in levels)
    if invoked and any(level is EvidenceLevel.MISSING for level in levels):
        return Verdict.PART
    if policy.supports(invoked=invoked, present=present, missing=missing):
        return Verdict.SUP
    if any(level >= EvidenceLevel.PRESENT for level in levels):
        return Verdict.PART
    return Verdict.INC


def _combine(
    routed: Verdict,
    surveyed: Verdict,
    atoms: tuple[AtomEvidence, ...],
) -> Verdict:
    if routed is Verdict.CEM:
        return Verdict.CEM
    if surveyed is Verdict.CEM:
        return Verdict.CEM
    if surveyed is Verdict.SUP:
        return Verdict.SUP
    if surveyed is Verdict.PART:
        return Verdict.PART
    if routed is Verdict.PART:
        return Verdict.PART
    if routed is Verdict.SUP and len(atoms) <= 1:
        return Verdict.SUP
    return Verdict.INC


def _cap_at_dynamic_partial(
    verdict: Verdict,
    aggregation: DynamicClaimAggregation | None,
) -> Verdict:
    """Do not let static quorum erase a decisive partial pristine observation."""

    if (
        aggregation is not None
        and aggregation.verdict is Verdict.PART
        and verdict is Verdict.SUP
    ):
        return Verdict.PART
    return verdict


def _merge_dynamic_atoms(
    atoms: tuple[AtomEvidence, ...],
    aggregation: DynamicClaimAggregation | None,
) -> tuple[tuple[AtomEvidence, ...], dict[str, object]]:
    """Override only unambiguously matching static atoms with pristine observations."""

    if aggregation is None:
        return atoms, {
            "available": False,
            "partial": False,
            "matched_targets": [],
            "unmatched_targets": [],
            "ambiguous_atoms": [],
        }
    effective: list[AtomEvidence] = []
    matched_targets: set[str] = set()
    ambiguous_atoms: list[str] = []
    partial = False
    for atom in atoms:
        matches = [
            candidate
            for candidate in aggregation.atoms
            if candidate.verdict is not Verdict.INC
            and _dynamic_atom_matches(atom, candidate)
        ]
        if len(matches) != 1:
            if len(matches) > 1:
                ambiguous_atoms.append(atom.name)
            effective.append(atom)
            continue
        dynamic = matches[0]
        matched_targets.add(dynamic.target_claim_id)
        if dynamic.verdict is Verdict.SUP:
            effective.append(
                replace(
                    atom,
                    level=max(atom.level, EvidenceLevel.REPO_INVOKED),
                    non_production_only=False,
                )
            )
        elif dynamic.verdict is Verdict.PART:
            effective.append(
                replace(atom, level=EvidenceLevel.PRESENT, non_production_only=False)
            )
            partial = True
        elif dynamic.verdict is Verdict.CEM:
            effective.append(
                replace(atom, level=EvidenceLevel.MISSING, non_production_only=False)
            )
        else:
            effective.append(atom)
    decisive_targets = {
        item.target_claim_id
        for item in aggregation.atoms
        if item.verdict is not Verdict.INC
    }
    return tuple(effective), {
        "available": True,
        "aggregate_verdict": aggregation.verdict.value,
        "coverage_complete": aggregation.coverage_complete,
        "targets_truncated": aggregation.targets_truncated,
        "partial": partial,
        "matched_targets": sorted(matched_targets),
        "unmatched_targets": sorted(decisive_targets - matched_targets),
        "ambiguous_atoms": sorted(ambiguous_atoms),
    }


def _dynamic_atom_matches(
    atom: AtomEvidence,
    dynamic: DynamicAtomAggregation,
) -> bool:
    values = (atom.name, *(item.alias for item in atom.aliases))
    joined = " ".join(values)
    group_keys = {
        group.key for group in dependency_candidate_groups(joined)
    }
    if dynamic.semantic_key in group_keys:
        return True
    normalized = " ".join(_normalize(value) for value in values)
    for alias in dynamic.aliases:
        token = _normalize(alias)
        if token in {"", "api", "client", "google", "python", "sdk"}:
            continue
        if len(token.replace(" ", "")) < 4:
            continue
        if re.search(rf"(?:^|\s){re.escape(token)}(?:$|\s)", normalized):
            return True
    return False


def _normalize(value: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", value.lower()).split())
