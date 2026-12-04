"""Stack-aware Execution Grounder router.

The router chooses the highest implemented deterministic rung for a claim/repo pair. Mixed
Python/JS repositories are evaluated per semantic dependency atom across both stacks; a
positive invocation in one stack cannot be negated merely because the same SDK is absent from
another stack. Agent proposals never decide a verdict; only pristine replay observations merge
with the deterministic stack routes.
"""

from __future__ import annotations

import json

from .base import Baseline
from .autonomous_dynamic import AutonomousDynamicBaseline
from .dependencies import (
    DependencyCandidateGroup,
    dependency_candidate_groups,
    dependency_groups_cover_clue,
)
from .js_static import JSStaticBaseline
from .onchain_oracle import OnchainOracleBaseline
from .static_linter import StaticLinterBaseline
from ..eg.stack import RepoStack, StackProfile, detect_stack, stack_diagnostic_detail
from ..schema import Claim, ClaimType, ClaimVerdict, Evidence, EvidenceKind, Submission, Verdict


class EGRouterBaseline(Baseline):
    id = "eg_router"

    def __init__(
        self,
        *,
        autonomous_dynamic: AutonomousDynamicBaseline | None = None,
        js_static: JSStaticBaseline | None = None,
        onchain: OnchainOracleBaseline | None = None,
        static: StaticLinterBaseline | None = None,
    ) -> None:
        super().__init__(backend=None)
        self._autonomous_dynamic = autonomous_dynamic
        self._js_static = js_static or JSStaticBaseline()
        self._onchain = onchain or OnchainOracleBaseline()
        self._static = static or StaticLinterBaseline()

    @property
    def backbone_id(self) -> str:
        if self._autonomous_dynamic is not None:
            return (
                "eg:cross-stack-atomic-router-v2+"
                f"{self._autonomous_dynamic.backbone_id}"
            )
        return "eg:cross-stack-atomic-router-v2+static-fallback"

    def judge(self, submission: Submission, claim: Claim) -> ClaimVerdict:
        dynamic = None
        if (
            self._autonomous_dynamic is not None
            and claim.type is not ClaimType.ONCHAIN_CONTRACT
        ):
            dynamic = self._autonomous_dynamic.judge(submission, claim)
        routed = self._judge_routed(submission, claim)
        if dynamic is None:
            return routed
        return _merge_autonomous_dynamic(dynamic, routed)

    def _judge_routed(self, submission: Submission, claim: Claim) -> ClaimVerdict:
        profile = detect_stack(submission.repo_path)
        if claim.type is ClaimType.ONCHAIN_CONTRACT:
            return _with_stack(self._onchain.judge(submission, claim), profile, route="onchain_oracle")

        supported_code_stacks = set(profile.stacks) & {RepoStack.PYTHON, RepoStack.JS_TS}
        groups = dependency_candidate_groups(claim.dependency)
        if len(supported_code_stacks) > 1 and groups:
            return self._judge_cross_stack(submission, claim, profile, groups)

        if RepoStack.PYTHON in supported_code_stacks and RepoStack.JS_TS not in supported_code_stacks:
            return self._guard_unmapped_negative(
                self._judge_python(submission, claim, profile), claim, profile, groups
            )

        if RepoStack.JS_TS in supported_code_stacks and RepoStack.PYTHON not in supported_code_stacks:
            return self._guard_unmapped_negative(
                self._judge_js_ts(submission, claim, profile), claim, profile, groups
            )

        # A Solidity directory in a mixed application is not enough to turn an SDK/capability
        # claim into an on-chain claim. Only fall back to the oracle when there is no implemented
        # code route for the claim.
        if RepoStack.SOLIDITY in profile.stacks and not supported_code_stacks:
            return _with_stack(self._onchain.judge(submission, claim), profile, route="onchain_oracle")

        dominant = _dominant_stack(profile)
        if dominant is RepoStack.PYTHON:
            return self._guard_unmapped_negative(
                self._judge_python(submission, claim, profile), claim, profile, groups
            )

        if dominant is RepoStack.JS_TS:
            return self._guard_unmapped_negative(
                self._judge_js_ts(submission, claim, profile), claim, profile, groups
            )
        if dominant is RepoStack.RUST:
            return _inc(
                claim,
                profile,
                route="rust_pending",
                kind=EvidenceKind.STATIC,
                rung="static",
                detail="Rust EG rung is not implemented yet",
            )
        if dominant is RepoStack.GO:
            return _inc(
                claim,
                profile,
                route="go_pending",
                kind=EvidenceKind.STATIC,
                rung="static",
                detail="Go EG rung is not implemented yet",
            )
        if dominant is RepoStack.MOBILE:
            return _inc(
                claim,
                profile,
                route="mobile_pending",
                kind=EvidenceKind.STATIC,
                rung="static",
                detail="mobile EG rung is not implemented yet",
            )

        return _inc(
            claim,
            profile,
            route="unsupported_stack",
            kind=EvidenceKind.STATIC,
            rung="static",
            detail=f"unsupported or empty repository stack: {profile.primary.value}",
        )

    def _judge_python(
        self,
        submission: Submission,
        claim: Claim,
        profile: StackProfile,
    ) -> ClaimVerdict:
        static = self._static.judge(submission, claim)
        if static.verdict is not Verdict.INC:
            return _with_stack(
                static,
                profile,
                route="python_static_after_agentic_dynamic",
            )
        return _inc(
            claim,
            profile,
            route="python_static_inconclusive_after_agentic_dynamic",
            kind=EvidenceKind.STATIC,
            rung="static",
            detail="Python static fallback was inconclusive",
            extra_evidence=static.evidence,
        )

    def _judge_js_ts(
        self,
        submission: Submission,
        claim: Claim,
        profile: StackProfile,
    ) -> ClaimVerdict:
        js_static = self._js_static.judge(submission, claim)
        if js_static.verdict is not Verdict.INC:
            return _with_stack(js_static, profile, route="js_ts_static")
        return _inc(
            claim,
            profile,
            route="js_ts_static_inconclusive",
            kind=EvidenceKind.STATIC,
            rung="static",
            detail="JS/TS static rung was inconclusive",
            extra_evidence=js_static.evidence,
        )

    def _judge_cross_stack(
        self,
        submission: Submission,
        claim: Claim,
        profile: StackProfile,
        groups: tuple[DependencyCandidateGroup, ...],
    ) -> ClaimVerdict:
        atoms = tuple(
            self._judge_atom(submission, claim, profile, group) for group in groups
        )
        verdict = _aggregate_atoms(atoms)
        clue_fully_covered = dependency_groups_cover_clue(claim.dependency, groups)
        if verdict is Verdict.CEM and not clue_fully_covered:
            verdict = Verdict.INC
        counts = {item.value: sum(atom.verdict is item for atom in atoms) for item in Verdict}
        detail = json.dumps(
            {
                "atom_count": len(atoms),
                "atom_verdict_counts": counts,
                "atoms": [
                    {"key": group.key, "verdict": atom.verdict.value}
                    for group, atom in zip(groups, atoms, strict=True)
                ],
                "clue_fully_covered": clue_fully_covered,
                "policy": "positive-any-stack; mixed-atoms-part; uncertainty-blocks-cem",
            },
            sort_keys=True,
        )
        rationale = {
            Verdict.SUP: "all resolved dependency atoms have invocation evidence",
            Verdict.CEM: "all dependency atoms have deterministic no-invocation evidence",
            Verdict.PART: "dependency atoms have mixed supported and unsupported evidence",
            Verdict.INC: "cross-stack dependency evidence is incomplete or ambiguous",
        }[verdict]
        return _with_stack(
            ClaimVerdict(
                claim_id=claim.id,
                verdict=verdict,
                rung="static-atomic",
                evidence=(
                    *(evidence for atom in atoms for evidence in atom.evidence),
                    Evidence(
                        kind=EvidenceKind.STATIC,
                        pointer="dependency_atoms",
                        detail=detail,
                    ),
                ),
                rationale=rationale,
            ),
            profile,
            route="cross_stack_atomic",
        )

    def _guard_unmapped_negative(
        self,
        verdict: ClaimVerdict,
        claim: Claim,
        profile: StackProfile,
        groups: tuple[DependencyCandidateGroup, ...],
    ) -> ClaimVerdict:
        if verdict.verdict is not Verdict.CEM or dependency_groups_cover_clue(
            claim.dependency, groups
        ):
            return verdict
        detail = (
            "negative evidence covered only recognized dependency aliases; unmapped claim "
            "components disable the project-level CEM path"
        )
        return _inc(
            claim,
            profile,
            route="negative_blocked_unmapped_claim_components",
            kind=EvidenceKind.STATIC,
            rung=verdict.rung,
            detail=detail,
            extra_evidence=verdict.evidence,
        )

    def _judge_atom(
        self,
        submission: Submission,
        claim: Claim,
        profile: StackProfile,
        group: DependencyCandidateGroup,
    ) -> ClaimVerdict:
        observations: list[ClaimVerdict] = []
        if RepoStack.PYTHON in profile.stacks and group.python_candidates:
            observations.append(
                self._static.judge_candidates(submission, claim, group.python_candidates)
            )
        if RepoStack.JS_TS in profile.stacks and group.js_ts_candidates:
            observations.append(
                self._js_static.judge_candidates(submission, claim, group.js_ts_candidates)
            )
        atom_verdict = _aggregate_stack_observations(observations)
        detail = json.dumps(
            {
                "atom": group.key,
                "matched_triggers": group.matched_triggers,
                "python_candidates": group.python_candidates,
                "js_ts_candidates": group.js_ts_candidates,
                "stack_verdicts": [item.verdict.value for item in observations],
                "verdict": atom_verdict.value,
            },
            sort_keys=True,
        )
        return ClaimVerdict(
            claim_id=claim.id,
            verdict=atom_verdict,
            rung="static-atomic",
            evidence=(
                *(evidence for item in observations for evidence in item.evidence),
                Evidence(
                    kind=EvidenceKind.STATIC,
                    pointer=f"dependency_atom:{group.key}",
                    detail=detail,
                ),
            ),
            rationale=f"cross-stack atom {group.key}: {atom_verdict.value}",
        )


def _aggregate_stack_observations(observations: list[ClaimVerdict]) -> Verdict:
    """A call in either implementation stack supports the same semantic dependency atom."""
    verdicts = {item.verdict for item in observations}
    if Verdict.SUP in verdicts:
        return Verdict.SUP
    if Verdict.PART in verdicts:
        return Verdict.PART
    if verdicts == {Verdict.CEM}:
        return Verdict.CEM
    return Verdict.INC


def _merge_autonomous_dynamic(
    dynamic: ClaimVerdict,
    routed: ClaimVerdict,
) -> ClaimVerdict:
    """Merge project-level routes without expanding partial runtime evidence."""

    if dynamic.verdict is Verdict.INC:
        return routed.model_copy(
            update={"evidence": (*dynamic.evidence, *routed.evidence)}
        )
    if dynamic.verdict in {Verdict.SUP, Verdict.CEM}:
        return dynamic.model_copy(
            update={"evidence": (*dynamic.evidence, *routed.evidence)}
        )
    return ClaimVerdict(
        claim_id=dynamic.claim_id,
        verdict=Verdict.PART,
        rung="agentic-dynamic",
        evidence=(*dynamic.evidence, *routed.evidence),
        rationale=dynamic.rationale,
    )


def _aggregate_atoms(atoms: tuple[ClaimVerdict, ...]) -> Verdict:
    """Conjunctive claim aggregation with fail-closed negative evidence."""
    if not atoms:
        return Verdict.INC
    verdicts = {item.verdict for item in atoms}
    if verdicts == {Verdict.SUP}:
        return Verdict.SUP
    if verdicts == {Verdict.CEM}:
        return Verdict.CEM
    if Verdict.SUP in verdicts or Verdict.PART in verdicts:
        return Verdict.PART
    return Verdict.INC


def _dominant_stack(profile: StackProfile) -> RepoStack:
    if profile.primary is not RepoStack.MIXED:
        return profile.primary
    priority = {
        RepoStack.SOLIDITY: 0,
        RepoStack.JS_TS: 1,
        RepoStack.PYTHON: 2,
        RepoStack.RUST: 3,
        RepoStack.GO: 4,
        RepoStack.MOBILE: 5,
    }

    def score(stack: RepoStack) -> tuple[int, int]:
        sources = profile.source_counts.get(stack.value, 0)
        manifests = profile.manifest_counts.get(stack.value, 0)
        return sources + manifests * 5, -priority.get(stack, 99)

    return max(profile.stacks, key=score, default=RepoStack.UNKNOWN)


def _with_stack(
    verdict: ClaimVerdict,
    profile: StackProfile,
    *,
    route: str,
    extra_evidence: tuple[Evidence, ...] = (),
) -> ClaimVerdict:
    return verdict.model_copy(
        update={
            "evidence": (
                Evidence(
                    kind=EvidenceKind.STATIC,
                    pointer="repo_stack",
                    detail=stack_diagnostic_detail(profile, route=route),
                ),
                *extra_evidence,
                *verdict.evidence,
            )
        }
    )


def _inc(
    claim: Claim,
    profile: StackProfile,
    *,
    route: str,
    kind: EvidenceKind,
    rung: str,
    detail: str,
    extra_evidence: tuple[Evidence, ...] = (),
) -> ClaimVerdict:
    return ClaimVerdict(
        claim_id=claim.id,
        verdict=Verdict.INC,
        rung=rung,
        evidence=(
            Evidence(
                kind=EvidenceKind.STATIC,
                pointer="repo_stack",
                detail=stack_diagnostic_detail(profile, route=route),
            ),
            *extra_evidence,
            Evidence(kind=kind, pointer=route, detail=detail),
        ),
        rationale=detail,
    )
