"""Two-phase autonomous discovery followed by deterministic pristine replay."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
import importlib.metadata
import json
from pathlib import Path
import time

from .dynamic_agent import DynamicProposalExplorer, E2BSandboxAgentExplorer
from .dynamic_models import AutonomousDynamicReview
from .report import redact_sensitive_text
from .dynamic_workspace import (
    DynamicRecipeCompileError,
    DynamicWorkspaceError,
    build_dynamic_workspace,
    compile_dynamic_proposal,
)
from .pristine_replay import PristineE2BReplayer, _matching
from ..bench.repos import RepoMaterialization
from ..bench.real_labeled import RealLabeledRecord


StageEvent = Callable[[str, str, float, str | None], None]


class AutonomousDynamicVerifier:
    def __init__(
        self,
        *,
        explorer: DynamicProposalExplorer | None = None,
        replayer: PristineE2BReplayer | None = None,
        budget_s: int = 600,
        max_feedback_rounds: int = 1,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.explorer = explorer or E2BSandboxAgentExplorer()
        self.replayer = replayer or PristineE2BReplayer(timeout_s=180)
        self.budget_s = budget_s
        self.max_feedback_rounds = max(0, max_feedback_rounds)
        self.clock = clock

    def review(
        self,
        record: RealLabeledRecord,
        materializations: tuple[RepoMaterialization, ...],
        *,
        repo_pins_path: str | Path,
        model_id: str,
        model_base_url: str | None = None,
        on_event: StageEvent | None = None,
    ) -> AutonomousDynamicReview:
        started = self.clock()
        diagnostics: list[str] = []
        try:
            index_started = self.clock()
            workspace = build_dynamic_workspace(
                record,
                materializations,
                repo_pins_path=repo_pins_path,
            )
            _emit(
                on_event,
                "dynamic_workspace",
                "completed",
                self.clock() - index_started,
                f"repos={len(workspace.repositories)}; targets={len(workspace.targets)}",
            )
        except DynamicWorkspaceError as exc:
            diagnostics.append(str(exc))
            return AutonomousDynamicReview(
                submission_id=record.id,
                status="failed_preflight",
                model_id=model_id,
                model_base_url=model_base_url,
                package_versions=_package_versions(),
                budget_s=self.budget_s,
                duration_s=self.clock() - started,
                diagnostics=tuple(diagnostics),
            )

        explorations = []
        exploration = None
        compiled = ()
        replays = ()
        feedback = None
        max_cycles = self.max_feedback_rounds + 1
        for cycle in range(1, max_cycles + 1):
            remaining = self.budget_s - (self.clock() - started)
            if remaining < 60:
                diagnostics.append("budget exhausted before another agent exploration")
                break
            replay_reserve = min(270, 90 + 60 * len(workspace.targets))
            exploration_budget = int(
                min(
                    420 if cycle == 1 else 240,
                    max(60, remaining - replay_reserve),
                )
            )
            explore_kwargs = {
                "model_id": model_id,
                "timeout_s": exploration_budget,
                "on_event": on_event,
            }
            if feedback is not None:
                explore_kwargs["feedback"] = feedback
            exploration = self.explorer.explore(workspace, **explore_kwargs)
            explorations.append(exploration)
            if exploration.proposal is None:
                diagnostics.append(exploration.detail or "sandbox agent produced no proposal")
                return AutonomousDynamicReview(
                    submission_id=record.id,
                    status="retry_failed" if replays else "agent_failed",
                    model_id=model_id,
                    model_base_url=model_base_url,
                    package_versions=_package_versions(),
                    budget_s=self.budget_s,
                    duration_s=self.clock() - started,
                    workspace=workspace,
                    exploration=exploration,
                    explorations=tuple(explorations),
                    compiled_recipes=compiled,
                    replays=replays,
                    diagnostics=tuple(diagnostics),
                )
            try:
                candidate_compiled = compile_dynamic_proposal(exploration.proposal, workspace)
            except DynamicRecipeCompileError as exc:
                diagnostics.append(f"agent recipe rejected: {exc}")
                _emit(on_event, "recipe_compile", "rejected", 0.0, str(exc))
                return AutonomousDynamicReview(
                    submission_id=record.id,
                    status="retry_failed" if replays else "proposal_rejected",
                    model_id=model_id,
                    model_base_url=model_base_url,
                    package_versions=_package_versions(),
                    budget_s=self.budget_s,
                    duration_s=self.clock() - started,
                    workspace=workspace,
                    exploration=exploration,
                    explorations=tuple(explorations),
                    compiled_recipes=compiled,
                    replays=replays,
                    diagnostics=tuple(diagnostics),
                )
            _emit(
                on_event,
                "recipe_compile",
                "completed",
                0.0,
                f"cycle={cycle}; recipes={len(candidate_compiled)}",
            )
            if self.clock() - started >= self.budget_s - 30:
                diagnostics.append("budget exhausted before pristine replay")
                return AutonomousDynamicReview(
                    submission_id=record.id,
                    status="budget_exhausted",
                    model_id=model_id,
                    model_base_url=model_base_url,
                    package_versions=_package_versions(),
                    budget_s=self.budget_s,
                    duration_s=self.clock() - started,
                    workspace=workspace,
                    exploration=exploration,
                    explorations=tuple(explorations),
                    compiled_recipes=compiled or candidate_compiled,
                    replays=replays,
                    diagnostics=tuple(diagnostics),
                )
            candidate_replays = self.replayer.replay_all(
                candidate_compiled,
                workspace,
                exploration_diff_present=bool(exploration.diff.strip()),
                on_event=on_event,
            )
            compiled = candidate_compiled
            replays = candidate_replays
            feedback = _pristine_no_call_feedback(replays, compiled)
            if feedback is None:
                status = (
                    "complete"
                    if replays and all(item.status not in {"unavailable"} for item in replays)
                    else "partial"
                )
                return AutonomousDynamicReview(
                    submission_id=record.id,
                    status=status,
                    model_id=model_id,
                    model_base_url=model_base_url,
                    package_versions=_package_versions(),
                    budget_s=self.budget_s,
                    duration_s=self.clock() - started,
                    workspace=workspace,
                    exploration=exploration,
                    explorations=tuple(explorations),
                    compiled_recipes=compiled,
                    replays=replays,
                    diagnostics=tuple(diagnostics),
                )
            if cycle < max_cycles:
                diagnostics.append(
                    f"pristine replay cycle {cycle} observed no target call; "
                    "feedback sent to agent"
                )
                _emit(on_event, "pristine_feedback", "retrying", 0.0, feedback)
            else:
                diagnostics.append(
                    f"pristine replay cycle {cycle} still observed no target call; "
                    "feedback retry limit exhausted"
                )

        status = "retry_exhausted" if replays else "budget_exhausted"
        return AutonomousDynamicReview(
            submission_id=record.id,
            status=status,
            model_id=model_id,
            model_base_url=model_base_url,
            package_versions=_package_versions(),
            budget_s=self.budget_s,
            duration_s=self.clock() - started,
            workspace=workspace,
            exploration=exploration,
            explorations=tuple(explorations),
            compiled_recipes=compiled,
            replays=replays,
            diagnostics=tuple(diagnostics),
        )


def write_autonomous_review(review: AutonomousDynamicReview, out_dir: str | Path) -> None:
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    (root / "review.json").write_text(
        redact_sensitive_text(review.model_dump_json(indent=2)),
        encoding="utf-8",
    )
    (root / "report.md").write_text(
        redact_sensitive_text(_markdown(review)),
        encoding="utf-8",
    )
    proposal = review.exploration.proposal if review.exploration else None
    (root / "proposal.json").write_text(
        redact_sensitive_text(
            proposal.model_dump_json(indent=2) if proposal else "null\n"
        ),
        encoding="utf-8",
    )
    exploration_records = review.explorations or (
        (review.exploration,) if review.exploration else ()
    )
    diffs = [
        f"### exploration-cycle-{index}\n{item.diff}"
        for index, item in enumerate(exploration_records, start=1)
        if item.diff.strip()
    ]
    (root / "agent_diff.patch").write_text(
        redact_sensitive_text("\n\n".join(diffs)),
        encoding="utf-8",
    )
    replay_payload = {
        "compiled_recipes": [item.model_dump(mode="json") for item in review.compiled_recipes],
        "replays": [item.model_dump(mode="json") for item in review.replays],
    }
    (root / "replay.json").write_text(
        redact_sensitive_text(
            json.dumps(replay_payload, ensure_ascii=False, indent=2)
        ),
        encoding="utf-8",
    )


def _markdown(review: AutonomousDynamicReview) -> str:
    verdicts = Counter(item.verdict.value for item in review.replays)
    lines = [
        f"# Autonomous dynamic review: {review.submission_id}",
        "",
        "## Summary",
        "",
        f"- Status: `{review.status}`",
        f"- Model: `{review.model_id}`",
        f"- Model endpoint: `{review.model_base_url or 'OpenAI default'}`",
        "- Runtime packages: `"
        + ", ".join(f"{key}={value}" for key, value in sorted(review.package_versions.items()))
        + "`",
        f"- Duration: `{review.duration_s:.2f}s / {review.budget_s}s`",
        f"- Repositories inspected: `{len(review.workspace.repositories) if review.workspace else 0}`",
        f"- Compiler-owned targets: `{len(review.workspace.targets) if review.workspace else 0}`",
        "- Verdicts: `" + ", ".join(f"{k}={v}" for k, v in sorted(verdicts.items())) + "`",
        "",
        "Agent exploration is planning evidence only. Every verdict below comes from a fresh "
        "pinned E2B replay without model credentials.",
        "",
    ]
    if review.workspace:
        lines.extend(
            (
                "## Pinned repositories",
                "",
                "| Index | Repository | Commit |",
                "| ---: | --- | --- |",
            )
        )
        for repo in review.workspace.repositories:
            lines.append(f"| {repo.repo_index} | {repo.canonical_url} | `{repo.commit_sha}` |")
        lines.append("")
    if review.replays:
        lines.extend(
            (
                "## Pristine replay results",
                "",
                "| Claim | Repo | Dependency | Action | Clean | Verdict | Rationale |",
                "| --- | ---: | --- | --- | --- | --- | --- |",
            )
        )
        compiled = {item.plan_hash: item for item in review.compiled_recipes}
        for replay in review.replays:
            recipe = compiled[replay.plan_hash].recipe
            lines.append(
                f"| {replay.claim_id} | {replay.repo_index} | `{recipe.import_name}` / "
                f"`{recipe.package_name}` | `{recipe.action.type.value}` | "
                f"{str(replay.source_clean).lower()} | `{replay.verdict.value}` | "
                f"{_cell(replay.rationale)} |"
            )
        lines.append("")
    if review.exploration:
        exploration_records = review.explorations or (review.exploration,)
        lines.extend(
            (
                "## Agent exploration",
                "",
                f"- Status: `{review.exploration.status}`",
                f"- Sandbox: `{review.exploration.sandbox_id or 'unknown'}`",
                f"- Exploration cycles: `{len(exploration_records)}`",
                "- Deterministic exploration checks: `"
                + str(sum(len(item.checks) for item in exploration_records))
                + "`",
                f"- Tool/model events captured: `{len(review.exploration.events)}`",
                f"- Exploratory working-copy diff: `{'present' if review.exploration.diff.strip() else 'none'}`",
                "",
            )
        )
    if review.diagnostics:
        lines.extend(("## Diagnostics", ""))
        lines.extend(f"- {_cell(item)}" for item in review.diagnostics)
        lines.append("")
    return "\n".join(lines)


def _cell(value: str) -> str:
    return " ".join(value.replace("|", "\\|").split())


def _pristine_no_call_feedback(replays, compiled) -> str | None:
    """Return bounded replay diagnostics only when a retryable target call was absent."""

    recipes = {item.plan_hash: item.recipe for item in compiled}
    failures = []
    infrastructure_failures = {"unavailable", "clone_failed", "pin_mismatch"}
    observed_statuses = {"call_observed", "contribution_observed", "call_observed_partial"}
    for replay in replays:
        recipe = recipes.get(replay.plan_hash)
        if (
            recipe is None
            or replay.status in infrastructure_failures
            or replay.status in observed_statuses
        ):
            continue
        if _matching(replay.trace_events, recipe.import_name, "call") is not None:
            continue
        failures.append(
            {
                "claim_id": replay.claim_id,
                "dependency": recipe.import_name,
                "rejected_recipe": recipe.model_dump(mode="json"),
                "replay_status": replay.status,
                "trace_status": replay.trace_status,
                "action_status": replay.action_status,
                "rationale": replay.rationale,
                "trace_events": list(replay.trace_events)[-30:],
                "steps": [
                    {
                        "stage": step.stage,
                        "status": step.status,
                        "exit_code": step.exit_code,
                        "stdout_tail": step.stdout[-2000:],
                        "stderr_tail": step.stderr[-2000:],
                    }
                    for step in replay.steps[-3:]
                ],
            }
        )
    if not failures:
        return None
    return (
        "The previous compiler-approved recipe produced no matching call in the fresh pristine "
        "sandbox. Do not resubmit an import-only action. Use the terminal to locate and execute "
        "a real project-authored constructor/function/route that reaches the dependency. "
        "Return a complete replacement proposal after your own execution succeeds.\n\n"
        + json.dumps(failures, ensure_ascii=False, default=str)
    )[:16_000]


def _emit(callback, stage: str, status: str, duration_s: float, detail: str | None) -> None:
    if callback is not None:
        callback(stage, status, duration_s, detail)


def _package_versions() -> dict[str, str]:
    out: dict[str, str] = {}
    for name in ("openai-agents", "e2b", "openai", "pydantic"):
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = "not-installed"
    return out
