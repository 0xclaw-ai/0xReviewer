"""Deterministic Claim Family canonicalization for extracted atomic assertions."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import re

from .models import ClaimReviewTier, SourceUnit


_IMPLEMENTATION_MARKERS = (
    "fastapi",
    "ixp",
    "langchain",
    "maestro",
    "mistral",
    "revalidation agent",
    "servicenow",
    "storage bucket",
    "ui automation",
    "uipath action center",
    "uipath rpa",
    "uipath",
)
_DETAIL_SECTIONS = (
    "ai compliance agent",
    "evidence collection",
    "revalidation agent",
    "solution components",
    "workflow",
)
_FAMILY_PRIORITY = {
    "workflow_orchestration": 10,
    "legacy_automation": 20,
    "document_processing": 30,
    "result_revalidation": 40,
    "remediation_revalidation": 42,
    "human_approval": 44,
    "approval_escalation": 46,
    "remediation_decision": 48,
    "remediation_recommendation": 50,
    "remediation_execution": 52,
    "incident_management": 54,
    "audit_trace": 56,
    "evidence_package_generation": 58,
    "evidence_distribution": 60,
    "evidence_collection": 70,
    "compliance_analysis": 80,
    "violation_detection": 90,
    "control_mapping": 100,
    "risk_prioritization": 105,
    "finding_generation": 108,
    "structured_output": 110,
    "schema_validation": 112,
    "evidence_normalization": 114,
    "evidence_grounding": 120,
    "risk_validation": 130,
    "continuous_compliance": 140,
    "enterprise_api": 150,
    "workflow_output": 125,
    "quality_outcomes": 900,
    "architecture": 910,
    "open_source": 920,
}
_TIER_PRIORITY = {
    ClaimReviewTier.DEPENDENCY_INVOCATION: 0,
    ClaimReviewTier.PRODUCT_BEHAVIOR: 1,
    ClaimReviewTier.WORKFLOW_INTEGRATION: 1,
    ClaimReviewTier.MARKETING_OUTCOME: 2,
}


@dataclass(frozen=True)
class ClaimFamilyAtom:
    source_unit: SourceUnit
    claimed_behavior: str
    dependency_candidate_id: str | None


@dataclass(frozen=True)
class ClaimFamilyGroup:
    family_id: str
    family_key: str
    review_tier: ClaimReviewTier
    canonical: ClaimFamilyAtom
    aliases: tuple[ClaimFamilyAtom, ...]


def cluster_claim_atoms(
    atoms: list[ClaimFamilyAtom],
    *,
    max_core_families: int = 20,
) -> tuple[tuple[ClaimFamilyGroup, ...], tuple[ClaimFamilyGroup, ...]]:
    """Cluster without embeddings, execution observations, or another model call."""
    grouped: dict[str, list[tuple[ClaimFamilyAtom, ClaimReviewTier]]] = {}
    for atom in atoms:
        family_key, tier = _family(atom)
        grouped.setdefault(family_key, []).append((atom, tier))
    _fold_generic_family_into_named_dependency(
        grouped,
        generic_family="enterprise_api",
        dependency_marker="fastapi",
    )

    families: list[ClaimFamilyGroup] = []
    for family_key, members in grouped.items():
        tier = min((item[1] for item in members), key=_TIER_PRIORITY.__getitem__)
        ordered = sorted((item[0] for item in members), key=_canonical_priority)
        digest = hashlib.sha256(family_key.encode("utf-8")).hexdigest()[:14]
        families.append(
            ClaimFamilyGroup(
                family_id=f"family:{digest}",
                family_key=family_key,
                review_tier=tier,
                canonical=ordered[0],
                aliases=tuple(ordered[1:]),
            )
        )
    families.sort(key=_family_priority)
    return tuple(families[:max_core_families]), tuple(families[max_core_families:])


def _family(atom: ClaimFamilyAtom) -> tuple[str, ClaimReviewTier]:
    if atom.dependency_candidate_id:
        return (
            f"dependency:{atom.dependency_candidate_id}",
            ClaimReviewTier.DEPENDENCY_INVOCATION,
        )

    text = _normalized(atom.claimed_behavior)
    section = _normalized(atom.source_unit.section or "")
    implementation_tier = (
        ClaimReviewTier.DEPENDENCY_INVOCATION
        if any(marker in text for marker in _IMPLEMENTATION_MARKERS)
        else ClaimReviewTier.PRODUCT_BEHAVIOR
    )
    if "remediation" in text and any(
        marker in text for marker in ("independently verif", "successfully resolved", "revalid")
    ):
        return "remediation_revalidation", implementation_tier
    if "action center" in text or "human-in-the-loop" in text or "human approval" in text:
        return "human_approval", implementation_tier
    if "escalat" in text and any(marker in text for marker in ("24 hour", "cso", "security officer")):
        return "approval_escalation", implementation_tier
    if "remediation path" in text or (
        "low risk" in text and "high risk" in text
    ):
        return "remediation_decision", ClaimReviewTier.PRODUCT_BEHAVIOR
    if "recommend" in text and "remediation" in text:
        return "remediation_recommendation", ClaimReviewTier.PRODUCT_BEHAVIOR
    if "disables the inactive account" in text or (
        "remediat" in text
        and any(
            marker in text for marker in ("automatically", "execute", "disables", "self-healing")
        )
    ):
        return "remediation_execution", implementation_tier
    if "servicenow" in text and "incident" in text:
        return "incident_management", implementation_tier
    if "audit trace" in text or ("records every remediation" in text):
        return "audit_trace", ClaimReviewTier.PRODUCT_BEHAVIOR
    if (
        "evidence package" in text
        and any(marker in text for marker in ("archive", "distribut", "email", "stakeholder", "upload"))
    ) or (
        "audit-ready reporting" in section and any(marker in text for marker in ("email", "upload"))
    ):
        return "evidence_distribution", implementation_tier
    if "evidence package" in text and "generat" in text:
        return "evidence_package_generation", ClaimReviewTier.PRODUCT_BEHAVIOR
    if "converted into" in text and "json" in text:
        return "evidence_normalization", ClaimReviewTier.PRODUCT_BEHAVIOR
    if "schema" in text:
        return "schema_validation", ClaimReviewTier.PRODUCT_BEHAVIOR
    if "json" in text:
        return "structured_output", ClaimReviewTier.PRODUCT_BEHAVIOR
    if "supported by" in text and "evidence" in text:
        return "evidence_grounding", ClaimReviewTier.PRODUCT_BEHAVIOR
    if "risk level" in text:
        return "risk_validation", ClaimReviewTier.PRODUCT_BEHAVIOR
    if "highest risk" in text or "highest-risk" in text or "priorit" in text:
        return "risk_prioritization", ClaimReviewTier.PRODUCT_BEHAVIOR
    if "soc 2" in text or "control mapping" in text or "appropriate control" in text:
        return "control_mapping", ClaimReviewTier.PRODUCT_BEHAVIOR
    if "violation" in text:
        return "violation_detection", ClaimReviewTier.PRODUCT_BEHAVIOR
    if "standardized compliance finding" in text or "standardised compliance finding" in text:
        return "finding_generation", ClaimReviewTier.PRODUCT_BEHAVIOR
    if (
        "revalid" in text
        or "ai-generated finding" in text
        or "generated finding is validated" in text
        or text.startswith("reviews the")
    ):
        return "result_revalidation", implementation_tier
    if "ixp" in text or "document processing" in text or "business documents" in text:
        return "document_processing", implementation_tier
    if "legacy" in text or "ui automation" in text or "uipath robots" in text:
        return "legacy_automation", implementation_tier
    if "evidence" in text and ("collect" in text or "multi-source" in text):
        return "evidence_collection", ClaimReviewTier.PRODUCT_BEHAVIOR
    if "rest api" in text or "enterprise integration" in text:
        return "enterprise_api", implementation_tier
    if "returned to the workflow" in text or "downstream" in text:
        return "workflow_output", ClaimReviewTier.WORKFLOW_INTEGRATION
    if (
        "workflow" in text
        or "end-to-end" in text
        or "coordinat" in text
        or "orchestrat" in text
        or "closed-loop" in text
        or "combining" in text
        or "integrating these technologies" in text
    ):
        return "workflow_orchestration", (
            implementation_tier
            if implementation_tier is ClaimReviewTier.DEPENDENCY_INVOCATION
            else ClaimReviewTier.WORKFLOW_INTEGRATION
        )
    if "continuous compliance" in text or "continuously validates" in text:
        return "continuous_compliance", ClaimReviewTier.PRODUCT_BEHAVIOR
    if "analy" in text or "compliance validation" in text:
        return "compliance_analysis", ClaimReviewTier.PRODUCT_BEHAVIOR
    if "open-source" in text or "open source" in text:
        return "open_source", ClaimReviewTier.MARKETING_OUTCOME
    if "modular" in text or "scalable" in text or "architecture" in text:
        return "architecture", ClaimReviewTier.MARKETING_OUTCOME
    if any(
        marker in text
        for marker in (
            "accurate",
            "accelerat",
            "auditable",
            "consistency",
            "governance",
            "improve",
            "manual",
            "reliability",
            "trust",
        )
    ):
        return "quality_outcomes", ClaimReviewTier.MARKETING_OUTCOME
    tokens = tuple(
        token
        for token in re.findall(r"[a-z0-9]+", text)
        if token
        not in {
            "a",
            "an",
            "and",
            "by",
            "for",
            "is",
            "of",
            "provides",
            "the",
            "to",
            "using",
            "with",
        }
    )
    fallback = "-".join(tokens[:5]) or "unclassified"
    return f"other:{fallback}", ClaimReviewTier.PRODUCT_BEHAVIOR


def _canonical_priority(atom: ClaimFamilyAtom) -> tuple[int, int, int, int, str]:
    text = atom.claimed_behavior.lower()
    section = (atom.source_unit.section or "").lower()
    implementation = 0 if any(marker in text for marker in _IMPLEMENTATION_MARKERS) else 1
    detail = 0 if any(marker in section for marker in _DETAIL_SECTIONS) else 1
    role = 0 if any(marker in text for marker in ("powered by", " for ", "uses ")) else 1
    if atom.dependency_candidate_id:
        return (implementation, role, detail, len(atom.claimed_behavior), atom.source_unit.id)
    return (implementation, detail, role, len(atom.claimed_behavior), atom.source_unit.id)


def _family_priority(family: ClaimFamilyGroup) -> tuple[int, int, str]:
    if family.family_key.startswith("dependency:"):
        family_rank = 0
    else:
        family_rank = _FAMILY_PRIORITY.get(family.family_key, 500)
    return (_TIER_PRIORITY[family.review_tier], family_rank, family.family_key)


def _normalized(value: str) -> str:
    return " ".join(value.lower().replace("–", "-").split())


def _fold_generic_family_into_named_dependency(
    grouped: dict[str, list[tuple[ClaimFamilyAtom, ClaimReviewTier]]],
    *,
    generic_family: str,
    dependency_marker: str,
) -> None:
    generic = grouped.get(generic_family)
    if not generic:
        return
    target = next(
        (
            key
            for key, members in grouped.items()
            if key.startswith("dependency:")
            and any(
                dependency_marker in _normalized(item.claimed_behavior)
                or dependency_marker in _normalized(item.source_unit.text)
                for item, _tier in members
            )
        ),
        None,
    )
    if target is not None:
        grouped[target].extend(generic)
        grouped.pop(generic_family)
