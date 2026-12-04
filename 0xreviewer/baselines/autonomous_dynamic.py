"""Harness adapter for autonomous E2B discovery and pristine replay.

The exploration agent never emits a verdict.  This module converts only compiler-owned
workspace targets and pristine replay observations into the baseline contract, caches one
review per project, and keeps incomplete composite claims conservative.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import json
import multiprocessing
import os
from pathlib import Path
import signal
import threading
import time
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from ..agentic.dynamic_models import AutonomousDynamicReview, DynamicClaimTier
from ..agentic.dynamic_reviewer import AutonomousDynamicVerifier, write_autonomous_review
from ..agentic.report import EventLog
from .base import Baseline
from ..bench.real_labeled import RealLabeledRecord
from ..bench.repos import RepoMaterialization
from ..schema import Claim, ClaimVerdict, Evidence, EvidenceKind, Submission, Verdict


class DynamicAtomAggregation(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    target_claim_id: str
    semantic_key: str
    import_name: str
    package_name: str
    aliases: tuple[str, ...] = ()
    tier: DynamicClaimTier
    repo_index: int | None = None
    replay_status: str = "not_replayed"
    source_clean: bool = False
    verdict: Verdict = Verdict.INC
    rationale: str = ""


class DynamicClaimAggregation(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    submission_id: str
    claim_id: str
    review_status: str
    verdict: Verdict
    rationale: str
    coverage_complete: bool = False
    claim_scope_complete: bool = False
    targets_truncated: bool = False
    eligible_target_count: int = Field(default=0, ge=0)
    selected_target_count: int = Field(default=0, ge=0)
    replayed_target_count: int = Field(default=0, ge=0)
    uncovered_semantic_keys: tuple[str, ...] = ()
    artifact_prefix: str
    atoms: tuple[DynamicAtomAggregation, ...] = ()


@dataclass
class AutonomousDynamicRuntime:
    """Trusted host-side context shared by every EG layer in one experiment."""

    records: dict[str, RealLabeledRecord]
    materializations: dict[str, tuple[RepoMaterialization, ...]]
    repo_pins_path: Path
    artifact_root: Path
    model_id: str
    model_base_url: str | None
    budget_s: int
    verifier: AutonomousDynamicVerifier
    _reviews: dict[str, AutonomousDynamicReview] = field(default_factory=dict, init=False)
    _aggregations: dict[tuple[str, str], DynamicClaimAggregation] = field(
        default_factory=dict,
        init=False,
    )
    _errors: dict[str, str] = field(default_factory=dict, init=False)

    def review(self, submission_id: str) -> AutonomousDynamicReview:
        cached = self._reviews.get(submission_id)
        if cached is not None:
            return cached
        record = self.records.get(submission_id)
        if record is None:
            raise KeyError(f"dynamic runtime has no record for {submission_id!r}")
        materializations = self.materializations.get(submission_id, ())
        project_dir = self.artifact_root / submission_id
        try:
            review = _review_with_hard_budget(
                self.verifier,
                record,
                materializations,
                repo_pins_path=self.repo_pins_path,
                model_id=self.model_id,
                model_base_url=self.model_base_url,
                budget_s=self.budget_s,
                event_path=project_dir / "events.jsonl",
            )
        except Exception as exc:
            self._errors[submission_id] = f"{type(exc).__name__}: {exc}"
            review = AutonomousDynamicReview(
                submission_id=submission_id,
                status=(
                    "budget_exhausted"
                    if isinstance(exc, TimeoutError)
                    else "adapter_failed"
                ),
                model_id=self.model_id,
                model_base_url=self.model_base_url,
                budget_s=self.budget_s,
                duration_s=float(self.budget_s if isinstance(exc, TimeoutError) else 0),
                diagnostics=(self._errors[submission_id],),
            )
        write_autonomous_review(review, project_dir)
        self._reviews[submission_id] = review
        return review

    def aggregation(self, submission_id: str, claim_id: str) -> DynamicClaimAggregation:
        key = (submission_id, claim_id)
        cached = self._aggregations.get(key)
        if cached is not None:
            return cached
        review = self.review(submission_id)
        aggregation = aggregate_autonomous_review(review, claim_id=claim_id)
        self._aggregations[key] = aggregation
        return aggregation

    def write_summary(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("w", encoding="utf-8", newline="\n") as stream:
            for key in sorted(self._aggregations):
                stream.write(self._aggregations[key].model_dump_json() + "\n")
            aggregated_submissions = {key[0] for key in self._aggregations}
            for submission_id, detail in sorted(self._errors.items()):
                if submission_id in aggregated_submissions:
                    continue
                stream.write(
                    json.dumps(
                        {
                            "submission_id": submission_id,
                            "review_status": "adapter_failed",
                            "verdict": Verdict.INC.value,
                            "detail": detail,
                        },
                        ensure_ascii=False,
                        sort_keys=True,
                    )
                    + "\n"
                )


def _review_with_hard_budget(
    verifier: AutonomousDynamicVerifier,
    record: RealLabeledRecord,
    materializations: tuple[RepoMaterialization, ...],
    *,
    repo_pins_path: Path,
    model_id: str,
    model_base_url: str | None,
    budget_s: int,
    event_path: Path,
) -> AutonomousDynamicReview:
    """Enforce the per-project wall-clock bound in the main experiment process."""

    if os.name == "nt":
        return _review_in_killable_process(
            verifier,
            record,
            materializations,
            repo_pins_path=repo_pins_path,
            model_id=model_id,
            model_base_url=model_base_url,
            budget_s=budget_s,
            event_path=event_path,
        )

    if (
        threading.current_thread() is not threading.main_thread()
        or not hasattr(signal, "SIGALRM")
        or not hasattr(signal, "setitimer")
    ):
        with EventLog(event_path) as events:
            return verifier.review(
                record,
                materializations,
                repo_pins_path=repo_pins_path,
                model_id=model_id,
                model_base_url=model_base_url,
                on_event=events.emit,
            )
    previous = signal.getsignal(signal.SIGALRM)

    def timeout(_signum: int, _frame: object) -> None:
        raise TimeoutError(f"hard project budget exhausted after {budget_s}s")

    signal.signal(signal.SIGALRM, timeout)
    signal.setitimer(signal.ITIMER_REAL, budget_s)
    try:
        with EventLog(event_path) as events:
            return verifier.review(
                record,
                materializations,
                repo_pins_path=repo_pins_path,
                model_id=model_id,
                model_base_url=model_base_url,
                on_event=events.emit,
            )
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def _review_in_killable_process(
    verifier: AutonomousDynamicVerifier,
    record: RealLabeledRecord,
    materializations: tuple[RepoMaterialization, ...],
    *,
    repo_pins_path: Path,
    model_id: str,
    model_base_url: str | None,
    budget_s: int,
    event_path: Path,
) -> AutonomousDynamicReview:
    """Enforce a real wall-clock budget where SIGALRM is unavailable."""

    context = multiprocessing.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(
        target=_review_process_worker,
        args=(
            sender,
            verifier,
            record,
            materializations,
            repo_pins_path,
            model_id,
            model_base_url,
            event_path,
        ),
        daemon=True,
    )
    process.start()
    sender.close()
    deadline = time.monotonic() + budget_s
    payload: dict[str, Any] | None = None
    try:
        while time.monotonic() < deadline:
            wait_s = min(0.5, max(0.01, deadline - time.monotonic()))
            if receiver.poll(wait_s):
                try:
                    payload = receiver.recv()
                except EOFError:
                    payload = None
                break
            if not process.is_alive():
                break
    finally:
        if process.is_alive():
            process.terminate()
        process.join(timeout=10)
        receiver.close()
        sender.close()
    if payload is None:
        if time.monotonic() >= deadline:
            raise TimeoutError(f"hard project budget exhausted after {budget_s}s")
        raise RuntimeError(f"dynamic worker exited without a result (exit_code={process.exitcode})")
    if "error" in payload:
        raise RuntimeError(str(payload["error"]))
    review_path = Path(str(payload["review_path"]))
    if not review_path.is_file():
        raise RuntimeError(f"dynamic worker did not persist its review: {review_path}")
    return AutonomousDynamicReview.model_validate_json(
        review_path.read_text(encoding="utf-8")
    )


def _review_process_worker(
    sender: Any,
    verifier: AutonomousDynamicVerifier,
    record: RealLabeledRecord,
    materializations: tuple[RepoMaterialization, ...],
    repo_pins_path: Path,
    model_id: str,
    model_base_url: str | None,
    event_path: Path,
) -> None:
    try:
        with EventLog(event_path) as events:
            review = verifier.review(
                record,
                materializations,
                repo_pins_path=repo_pins_path,
                model_id=model_id,
                model_base_url=model_base_url,
                on_event=events.emit,
            )
        write_autonomous_review(review, event_path.parent)
        sender.send({"review_path": str(event_path.parent / "review.json")})
    except Exception as exc:
        sender.send({"error": f"{type(exc).__name__}: {exc}"})
    finally:
        sender.close()


class AutonomousDynamicBaseline(Baseline):
    """Expose conservative autonomous dynamic evidence through ``Baseline.judge``."""

    id = "autonomous_e2b_dynamic"

    def __init__(self, runtime: AutonomousDynamicRuntime) -> None:
        super().__init__(backend=None)
        self.runtime = runtime

    @property
    def backbone_id(self) -> str:
        return f"e2b:agent-discovery+pristine-replay:{self.runtime.model_id}"

    def aggregation(
        self,
        submission: Submission,
        claim: Claim,
    ) -> DynamicClaimAggregation | None:
        try:
            return self.runtime.aggregation(submission.id, claim.id)
        except Exception:
            return None

    def judge(self, submission: Submission, claim: Claim) -> ClaimVerdict:
        try:
            aggregation = self.runtime.aggregation(submission.id, claim.id)
        except Exception as exc:
            detail = f"autonomous dynamic adapter failed closed: {type(exc).__name__}: {exc}"
            return ClaimVerdict(
                claim_id=claim.id,
                verdict=Verdict.INC,
                rung="dynamic",
                evidence=(
                    Evidence(
                        kind=EvidenceKind.DYNAMIC,
                        pointer=f"dynamic/{submission.id}/events.jsonl",
                        detail=detail,
                    ),
                ),
                rationale=detail,
            )

        evidence = [
            Evidence(
                kind=EvidenceKind.DYNAMIC,
                pointer=f"{aggregation.artifact_prefix}/review.json",
                detail=json.dumps(
                    {
                        "review_status": aggregation.review_status,
                        "coverage_complete": aggregation.coverage_complete,
                        "claim_scope_complete": aggregation.claim_scope_complete,
                        "targets_truncated": aggregation.targets_truncated,
                        "eligible_target_count": aggregation.eligible_target_count,
                        "selected_target_count": aggregation.selected_target_count,
                        "replayed_target_count": aggregation.replayed_target_count,
                        "uncovered_semantic_keys": aggregation.uncovered_semantic_keys,
                        "verdict": aggregation.verdict.value,
                    },
                    sort_keys=True,
                ),
            )
        ]
        for atom in aggregation.atoms:
            evidence.append(
                Evidence(
                    kind=(
                        EvidenceKind.TRACE_SPAN
                        if atom.verdict is not Verdict.INC
                        else EvidenceKind.DYNAMIC
                    ),
                    pointer=(
                        f"{aggregation.artifact_prefix}/replay.json#{atom.target_claim_id}"
                    ),
                    detail=json.dumps(atom.model_dump(mode="json"), sort_keys=True),
                )
            )
        return ClaimVerdict(
            claim_id=claim.id,
            verdict=aggregation.verdict,
            rung=(
                "agentic-dynamic"
                if aggregation.verdict is not Verdict.INC
                else "dynamic"
            ),
            evidence=tuple(evidence),
            rationale=aggregation.rationale,
        )


def aggregate_autonomous_review(
    review: AutonomousDynamicReview,
    *,
    claim_id: str,
) -> DynamicClaimAggregation:
    artifact_prefix = f"dynamic/{review.submission_id}"
    workspace = review.workspace
    if workspace is None:
        rationale = "; ".join(review.diagnostics) or "dynamic workspace was unavailable"
        return DynamicClaimAggregation(
            submission_id=review.submission_id,
            claim_id=claim_id,
            review_status=review.status,
            verdict=Verdict.INC,
            rationale=rationale,
            artifact_prefix=artifact_prefix,
        )

    replay_by_claim = {item.claim_id: item for item in review.replays}
    atoms: list[DynamicAtomAggregation] = []
    for target in workspace.targets:
        replay = replay_by_claim.get(target.claim_id)
        aliases = tuple(
            dict.fromkeys(
                (
                    target.semantic_key,
                    target.import_name,
                    target.import_name.split(".", 1)[0],
                    target.package_name,
                    target.package_name.replace("-", " "),
                )
            )
        )
        atoms.append(
            DynamicAtomAggregation(
                target_claim_id=target.claim_id,
                semantic_key=target.semantic_key,
                import_name=target.import_name,
                package_name=target.package_name,
                aliases=aliases,
                tier=target.tier,
                repo_index=replay.repo_index if replay else target.preferred_repo_index,
                replay_status=replay.status if replay else "not_replayed",
                source_clean=replay.source_clean if replay else False,
                verdict=replay.verdict if replay else Verdict.INC,
                rationale=replay.rationale if replay else "target was not replayed",
            )
        )

    atom_verdicts = tuple(item.verdict for item in atoms)
    coverage_complete = (
        workspace.claim_scope_complete
        and not workspace.targets_truncated
        and len(workspace.targets) == workspace.eligible_target_count
        and len(review.replays) == len(workspace.targets)
    )
    all_sup = bool(atom_verdicts) and all(item is Verdict.SUP for item in atom_verdicts)
    all_cem = bool(atom_verdicts) and all(item is Verdict.CEM for item in atom_verdicts)
    any_positive = any(item in {Verdict.SUP, Verdict.PART} for item in atom_verdicts)
    if all_sup and coverage_complete:
        verdict = Verdict.SUP
        rationale = "every compiler-owned claim atom was supported by pristine replay"
    elif all_cem and coverage_complete and all(item.source_clean for item in atoms):
        verdict = Verdict.CEM
        rationale = "every fully covered claim atom completed cleanly without a target call"
    elif any_positive:
        verdict = Verdict.PART
        rationale = (
            "pristine replay supported at least one claim atom, but composite coverage or "
            "product contribution remained incomplete"
        )
    else:
        verdict = Verdict.INC
        rationale = (
            "; ".join(review.diagnostics)
            or "no pristine replay produced a decisive supported claim atom"
        )

    counts = Counter(item.value for item in atom_verdicts)
    if counts:
        rationale += "; atom_verdicts=" + ",".join(
            f"{key}:{counts[key]}" for key in sorted(counts)
        )
    return DynamicClaimAggregation(
        submission_id=review.submission_id,
        claim_id=claim_id,
        review_status=review.status,
        verdict=verdict,
        rationale=rationale,
        coverage_complete=coverage_complete,
        claim_scope_complete=workspace.claim_scope_complete,
        targets_truncated=workspace.targets_truncated,
        eligible_target_count=workspace.eligible_target_count,
        selected_target_count=len(workspace.targets),
        replayed_target_count=len(review.replays),
        uncovered_semantic_keys=workspace.uncovered_semantic_keys,
        artifact_prefix=artifact_prefix,
        atoms=tuple(atoms),
    )
