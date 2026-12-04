"""Claim-conditioned adaptations of two external agent-judge frameworks."""

from __future__ import annotations

from pathlib import Path

from .base import Baseline
from .metadata_llm import metadata_context
from .readonly_agent import (
    ReadOnlyRepoContext,
    build_readonly_repo_context,
)
from .redacted_context import build_redacted_repo_context
from .text_llm import parse_verdict
from ..harness.backends import LLMBackend
from ..schema import Claim, ClaimVerdict, Evidence, EvidenceKind, Submission, Verdict


_PROMPT_DIR = Path(__file__).parent / "prompts"
_AAAJ_PLAN = (_PROMPT_DIR / "agent_as_judge_plan.txt").read_text(encoding="utf-8")
_AAAJ_DECIDE = (_PROMPT_DIR / "agent_as_judge_decide.txt").read_text(encoding="utf-8")
_CV_REQUIREMENT = (_PROMPT_DIR / "codevisionary_requirement.txt").read_text(encoding="utf-8")
_CV_EVIDENCE = (_PROMPT_DIR / "codevisionary_evidence.txt").read_text(encoding="utf-8")
_CV_NEGOTIATE = (_PROMPT_DIR / "codevisionary_negotiate.txt").read_text(encoding="utf-8")
_AAAJ_FULL_PLAN = (_PROMPT_DIR / "agent_as_judge_full_plan.txt").read_text(
    encoding="utf-8"
)
_AAAJ_FULL_EVIDENCE = (_PROMPT_DIR / "agent_as_judge_full_evidence.txt").read_text(
    encoding="utf-8"
)
_AAAJ_FULL_DECIDE = (_PROMPT_DIR / "agent_as_judge_full_decide.txt").read_text(
    encoding="utf-8"
)
_CV_FULL_EVIDENCE = (_PROMPT_DIR / "codevisionary_full_evidence.txt").read_text(
    encoding="utf-8"
)
_CV_JUDGE = (_PROMPT_DIR / "codevisionary_judge.txt").read_text(encoding="utf-8")
_CV_CONSENSUS = (_PROMPT_DIR / "codevisionary_consensus.txt").read_text(
    encoding="utf-8"
)

_FULL_CONTEXT_MAX_FILES = 64
_FULL_CONTEXT_MAX_FILE_CHARS = 6000
_FULL_CONTEXT_MAX_TOTAL_CHARS = 120000


class AgentAsJudgeAdaptedBaseline(Baseline):
    """Two-step evidence-plan adaptation of Agent-as-a-Judge for repository claims."""

    id = "agent_as_judge_adapted"

    def __init__(self, backend: LLMBackend) -> None:
        super().__init__(backend)
        self.prompt_template = _AAAJ_PLAN + "\n" + _AAAJ_DECIDE

    def judge(self, submission: Submission, claim: Claim) -> ClaimVerdict:
        context = build_redacted_repo_context(submission)
        if not context.files:
            return _inc(claim, "no repository files available for adapted Agent-as-a-Judge")
        plan = self.backend.complete(
            _AAAJ_PLAN.format(
                metadata=metadata_context(submission),
                pitch=submission.pitch,
                readme=submission.readme,
                claim_type=claim.type.value,
                dependency=claim.dependency,
                claim=claim.text,
                repo_context=context.text,
            )
        )
        decision = self.backend.complete(
            _AAAJ_DECIDE.format(
                claim_type=claim.type.value,
                dependency=claim.dependency,
                claim=claim.text,
                evidence_plan=plan[:6000],
                repo_context=context.text,
            )
        )
        return _llm_verdict(
            claim,
            verdict=parse_verdict(decision),
            rung="adapted-agent-judge",
            detail=(
                f"adapted external baseline with redacted structural context; "
                f"read {len(context.files)} files; "
                f"plan={plan[:240]}; decision={decision[:320]}"
            ),
            rationale=decision,
        )


class CodeVisionaryAdaptedBaseline(Baseline):
    """Two-stage, multi-perspective negotiation adaptation of CodeVisionary."""

    id = "codevisionary_adapted"

    def __init__(self, backend: LLMBackend) -> None:
        super().__init__(backend)
        self.prompt_template = (
            _CV_REQUIREMENT + "\n" + _CV_EVIDENCE + "\n" + _CV_NEGOTIATE
        )

    def judge(self, submission: Submission, claim: Claim) -> ClaimVerdict:
        context = build_redacted_repo_context(submission)
        if not context.files:
            return _inc(claim, "no repository files available for adapted CodeVisionary")
        requirement = self.backend.complete(
            _CV_REQUIREMENT.format(
                metadata=metadata_context(submission),
                pitch=submission.pitch,
                readme=submission.readme,
                claim_type=claim.type.value,
                dependency=claim.dependency,
                claim=claim.text,
            )
        )
        evidence = self.backend.complete(
            _CV_EVIDENCE.format(
                claim_type=claim.type.value,
                dependency=claim.dependency,
                claim=claim.text,
                requirement_analysis=requirement[:6000],
                repo_context=context.text,
            )
        )
        negotiation = self.backend.complete(
            _CV_NEGOTIATE.format(
                claim_type=claim.type.value,
                dependency=claim.dependency,
                claim=claim.text,
                requirement_analysis=requirement[:6000],
                evidence_analysis=evidence[:6000],
            )
        )
        return _llm_verdict(
            claim,
            verdict=parse_verdict(negotiation),
            rung="adapted-codevisionary",
            detail=(
                f"adapted external baseline with redacted structural context; "
                f"read {len(context.files)} files; "
                f"requirement={requirement[:180]}; evidence={evidence[:220]}; "
                f"negotiation={negotiation[:260]}"
            ),
            rationale=negotiation,
        )


class AgentAsJudgeFullRepositoryBaseline(Baseline):
    """Planning, evidence collection, and judgment over full source excerpts."""

    id = "agent_as_judge_full_repository"

    def __init__(self, backend: LLMBackend) -> None:
        super().__init__(backend)
        self.prompt_template = (
            _AAAJ_FULL_PLAN + "\n" + _AAAJ_FULL_EVIDENCE + "\n" + _AAAJ_FULL_DECIDE
        )

    def judge(self, submission: Submission, claim: Claim) -> ClaimVerdict:
        context = _full_context(submission, claim)
        if not context.files:
            return _inc(claim, "no repository files available for full Agent-as-a-Judge")
        common = _claim_fields(submission, claim)
        plan = self.backend.complete(_AAAJ_FULL_PLAN.format(**common))
        observations = self.backend.complete(
            _AAAJ_FULL_EVIDENCE.format(
                **common,
                evidence_plan=plan[:8000],
                repo_context=context.text,
            )
        )
        decision = self.backend.complete(
            _AAAJ_FULL_DECIDE.format(
                **common,
                evidence_plan=plan[:8000],
                evidence_observations=observations[:12000],
            )
        )
        return _llm_verdict(
            claim,
            verdict=parse_verdict(decision),
            rung="agent-as-judge-full-repository",
            detail=(
                "full workflow adaptation using raw source excerpts with credential values "
                f"removed; read {len(context.files)} files"
                f"{' (bounded context truncated)' if context.truncated else ''}; "
                f"plan={plan[:180]}; observations={observations[:220]}; "
                f"decision={decision[:260]}"
            ),
            rationale=decision,
        )


class CodeVisionaryFullRepositoryBaseline(Baseline):
    """Requirement distillation plus three-judge negotiation over source excerpts."""

    id = "codevisionary_full_repository"
    _PERSPECTIVES = (
        "invocation and data-flow correctness",
        "entry-path reachability and integration completeness",
        "mocks, hardcoded outputs, stubs, and contradictory evidence",
    )

    def __init__(self, backend: LLMBackend) -> None:
        super().__init__(backend)
        self.prompt_template = (
            _CV_REQUIREMENT
            + "\n"
            + _CV_FULL_EVIDENCE
            + "\n"
            + _CV_JUDGE
            + "\n"
            + _CV_CONSENSUS
        )

    def judge(self, submission: Submission, claim: Claim) -> ClaimVerdict:
        context = _full_context(submission, claim)
        if not context.files:
            return _inc(claim, "no repository files available for full CodeVisionary")
        common = _claim_fields(submission, claim)
        requirements = self.backend.complete(_CV_REQUIREMENT.format(**common))
        evidence = self.backend.complete(
            _CV_FULL_EVIDENCE.format(
                **common,
                requirement_analysis=requirements[:8000],
                repo_context=context.text,
            )
        )
        judgments = tuple(
            self.backend.complete(
                _CV_JUDGE.format(
                    **common,
                    perspective=perspective,
                    requirement_analysis=requirements[:8000],
                    evidence_analysis=evidence[:14000],
                )
            )
            for perspective in self._PERSPECTIVES
        )
        rendered_judgments = "\n\n".join(
            f"JUDGE {index + 1}:\n{judgment[:6000]}"
            for index, judgment in enumerate(judgments)
        )
        consensus = self.backend.complete(
            _CV_CONSENSUS.format(
                **common,
                requirement_analysis=requirements[:8000],
                evidence_analysis=evidence[:12000],
                judge_reports=rendered_judgments,
            )
        )
        return _llm_verdict(
            claim,
            verdict=parse_verdict(consensus),
            rung="codevisionary-full-repository",
            detail=(
                "full two-stage, three-judge adaptation using raw source excerpts with "
                f"credential values removed; read {len(context.files)} files"
                f"{' (bounded context truncated)' if context.truncated else ''}; "
                f"requirements={requirements[:160]}; evidence={evidence[:180]}; "
                f"judges={' | '.join(item[:100] for item in judgments)}; "
                f"consensus={consensus[:240]}"
            ),
            rationale=consensus,
        )


def _full_context(submission: Submission, claim: Claim) -> ReadOnlyRepoContext:
    return build_readonly_repo_context(
        submission,
        claim,
        max_files=_FULL_CONTEXT_MAX_FILES,
        max_file_chars=_FULL_CONTEXT_MAX_FILE_CHARS,
        max_total_chars=_FULL_CONTEXT_MAX_TOTAL_CHARS,
    )


def _claim_fields(submission: Submission, claim: Claim) -> dict[str, str]:
    return {
        "metadata": metadata_context(submission),
        "pitch": submission.pitch,
        "readme": submission.readme,
        "claim_type": claim.type.value,
        "dependency": claim.dependency,
        "claim": claim.text,
    }


def _llm_verdict(
    claim: Claim,
    *,
    verdict: Verdict,
    rung: str,
    detail: str,
    rationale: str,
) -> ClaimVerdict:
    return ClaimVerdict(
        claim_id=claim.id,
        verdict=verdict,
        rung=rung,
        evidence=(Evidence(kind=EvidenceKind.TEXT, pointer="adapted_external_judge", detail=detail),),
        rationale=rationale[:500],
    )


def _inc(claim: Claim, detail: str) -> ClaimVerdict:
    return ClaimVerdict(
        claim_id=claim.id,
        verdict=Verdict.INC,
        rung="adapted-external",
        evidence=(Evidence(kind=EvidenceKind.TEXT, pointer="repo_context", detail=detail),),
        rationale=detail,
    )
