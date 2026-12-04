"""Unified experiment runner for the real labeled benchmark."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import importlib.metadata
import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict, Field

from ..agentic.dynamic_agent import E2BSandboxAgentExplorer
from ..agentic.dynamic_reviewer import AutonomousDynamicVerifier
from ..baselines.autonomous_dynamic import (
    AutonomousDynamicBaseline,
    AutonomousDynamicRuntime,
)
from ..baselines.base import Baseline
from ..baselines.cmu_paper_reviewer import CMUPaperReviewerCEMAdapter
from ..baselines.constant import AlwaysSupBaseline
from ..baselines.eg_router import EGRouterBaseline
from ..baselines.evidence_survey import EvidenceSurveyBaseline
from ..baselines.external_judges import (
    AgentAsJudgeAdaptedBaseline,
    AgentAsJudgeFullRepositoryBaseline,
    CodeVisionaryAdaptedBaseline,
    CodeVisionaryFullRepositoryBaseline,
)
from ..baselines.js_static import JSStaticBaseline
from ..baselines.metadata_llm import MetadataLLMJudge
from ..baselines.onchain_oracle import OnchainOracleBaseline
from ..baselines.readonly_agent import ReadOnlyAgentJudge
from ..baselines.sandbox_smoke import SandboxSmokeBaseline
from ..baselines.static_linter import StaticLinterBaseline
from ..baselines.text_llm import TextLLMJudge
from ..bench.real_labeled import RealLabeledRecord, load_real_labeled_markdown
from ..bench.annotation import load_completed_annotations
from ..bench.repos import (
    first_available_repo_paths,
    materialize_repos_for_records,
    repo_status_by_submission,
)
from ..bench.splits import SplitManifest, build_split_manifest, split_manifest_hash
from .backends import (
    LLMBackend,
    OpenAIBackend,
    resolve_openai_compatible_endpoint,
)
from .env import load_dotenv
from .metrics import MetricsReport, compute_metrics
from .runner import _prompt_hash, run, write_jsonl
from ..rubric import ClaimLabel
from ..schema import Claim, ResultRow, Submission

DEFAULT_MODEL_ID = "gpt-4.1-mini-2025-04-14"
DEFAULT_AGENT_MODEL = "gpt-5.4-mini"
README_MAX_CHARS = 20000


class ExperimentRecord(Protocol):
    """Label-free source fields needed to construct a baseline submission."""

    id: str
    source: str
    project: str
    event: str
    award_status: str
    project_url: str
    repo_url: str
    dependency_clues: str
    claim: Claim


class JudgeRunInfo(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    judge_id: str
    backbone_id: str
    prompt_hash: str
    rows_path: str
    metrics_path: str
    row_count: int


class RunManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset_path: str
    dataset_hash: str
    split_name: str
    canonical_split: str
    split_hash: str
    seed: int
    model_id: str
    base_url: str | None = None
    dynamic_verifier: str = "disabled"
    agent_model: str | None = None
    agent_base_url: str | None = None
    dynamic_budget_seconds: int | None = None
    repo_pins_path: str | None = None
    repo_pins_hash: str | None = None
    submission_ids: tuple[str, ...] = ()
    clone_repos: bool
    repo_cache_dir: str
    out_dir: str
    git_commit: str | None = None
    created_at_utc: str
    python: str
    package_versions: dict[str, str] = Field(default_factory=dict)
    command_args: dict[str, Any] = Field(default_factory=dict)
    scoring_labels_path: str | None = None
    scoring_labels_hash: str | None = None
    scoring_label_status: str = "legacy_development_labels"
    scoring_annotator_ids: tuple[str, ...] = ()
    scoring_label_counts: dict[str, int] = Field(default_factory=dict)
    formal_gold: bool = False
    publication_eligible: bool = False
    judges: tuple[JudgeRunInfo, ...]


class ExperimentResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    manifest: RunManifest
    split_manifest: SplitManifest
    metrics: dict[str, MetricsReport]


def make_judge(
    judge_id: str,
    *,
    model_id: str = DEFAULT_MODEL_ID,
    base_url: str | None = None,
    backend: LLMBackend | None = None,
    autonomous_dynamic: AutonomousDynamicBaseline | None = None,
) -> Baseline:
    """Factory for current and future harness-compatible baselines."""
    if judge_id == "always_sup":
        return AlwaysSupBaseline()
    if judge_id == "eg_router":
        return EGRouterBaseline(autonomous_dynamic=autonomous_dynamic)
    if judge_id == "eg_evidence_survey":
        return EvidenceSurveyBaseline(
            backend or OpenAIBackend(model_id, base_url=base_url),
            dynamic=autonomous_dynamic,
            router=EGRouterBaseline(autonomous_dynamic=autonomous_dynamic),
        )
    if judge_id == "atomic_eg":
        raise ValueError(
            "batch atomic_eg is disabled because it can trigger unbounded external work; "
            "use `python -m 0xreviewer.harness.agentic_review --submission-id ...`"
        )
    if judge_id == "js_ts_static":
        return JSStaticBaseline()
    if judge_id == "onchain_oracle":
        return OnchainOracleBaseline()
    if judge_id == "sandbox_smoke":
        return SandboxSmokeBaseline()
    if judge_id == "static_linter":
        return StaticLinterBaseline()
    if judge_id == "t1_text_llm":
        return TextLLMJudge(backend or OpenAIBackend(model_id, base_url=base_url))
    if judge_id == "t2_metadata":
        return MetadataLLMJudge(backend or OpenAIBackend(model_id, base_url=base_url))
    if judge_id == "t3_readonly_agent":
        return ReadOnlyAgentJudge(backend or OpenAIBackend(model_id, base_url=base_url))
    if judge_id == "agent_as_judge_adapted":
        return AgentAsJudgeAdaptedBaseline(backend or OpenAIBackend(model_id, base_url=base_url))
    if judge_id == "agent_as_judge_full_repository":
        return AgentAsJudgeFullRepositoryBaseline(
            backend or OpenAIBackend(model_id, base_url=base_url)
        )
    if judge_id == "codevisionary_adapted":
        return CodeVisionaryAdaptedBaseline(backend or OpenAIBackend(model_id, base_url=base_url))
    if judge_id == "codevisionary_full_repository":
        return CodeVisionaryFullRepositoryBaseline(
            backend or OpenAIBackend(model_id, base_url=base_url)
        )
    if judge_id == "cmu_paper_reviewer_cem_adapter":
        return CMUPaperReviewerCEMAdapter(
            backend or OpenAIBackend(model_id, base_url=base_url)
        )
    raise ValueError(
        "unknown judge "
        f"{judge_id!r}; registered: always_sup, eg_router, "
        "js_ts_static, onchain_oracle, sandbox_smoke, "
        "static_linter, eg_evidence_survey, "
        "t1_text_llm, t2_metadata, t3_readonly_agent, agent_as_judge_adapted, "
        "agent_as_judge_full_repository, codevisionary_adapted, "
        "codevisionary_full_repository, cmu_paper_reviewer_cem_adapter"
    )


def run_experiment(
    *,
    dataset_path: str | Path,
    split_name: str,
    judge_ids: tuple[str, ...],
    out_dir: str | Path,
    repo_cache_dir: str | Path,
    seed: int = 0,
    model_id: str = DEFAULT_MODEL_ID,
    base_url: str | None = None,
    clone_repos: bool = True,
    backend: LLMBackend | None = None,
    labels_path: str | Path | None = None,
    command_args: dict[str, Any] | None = None,
    agent_model: str = DEFAULT_AGENT_MODEL,
    budget_seconds: int = 600,
    repo_pins_path: str | Path = "dataset/repo_pins_v1.jsonl",
    submission_ids: tuple[str, ...] = (),
) -> ExperimentResult:
    """Run judges over one fixed split and write JSONL, metrics, and manifests."""
    dataset = Path(dataset_path)
    out = Path(out_dir)
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"refusing to overwrite non-empty run directory: {out}")
    out.mkdir(parents=True, exist_ok=True)
    records = load_real_labeled_markdown(dataset)
    split_manifest = build_split_manifest(records, seed=seed)
    if split_name == "all":
        canonical_split = "all"
        selected = records
    else:
        canonical_split = split_manifest.canonical_split(split_name)
        selected_ids = {record.submission_id for record in split_manifest.records_for(split_name)}
        selected = [record for record in records if record.id in selected_ids]
    requested_ids = tuple(dict.fromkeys(submission_ids))
    if requested_ids:
        available_ids = {record.id for record in selected}
        missing = set(requested_ids) - available_ids
        if missing:
            raise ValueError(
                "requested submission IDs are absent from the selected split: "
                + ", ".join(sorted(missing))
            )
        requested_set = set(requested_ids)
        selected = [record for record in selected if record.id in requested_set]

    materializations = materialize_repos_for_records(
        selected,
        repo_cache_dir,
        clone=clone_repos,
    )
    repo_paths = first_available_repo_paths(materializations)
    repo_status = repo_status_by_submission(materializations)
    materializations_by_submission = {
        record.id: tuple(item for item in materializations if item.submission_id == record.id)
        for record in selected
    }
    submissions = [
        experiment_submission(
            record,
            repo_path=repo_paths.get(record.id),
            repo_paths=tuple(
                item.local_path
                for item in materializations_by_submission[record.id]
                if item.status == "available" and item.local_path
            ),
            repo_status=repo_status.get(record.id, "unavailable"),
            split=canonical_split,
        )
        for record in selected
    ]
    labels, label_info = _scoring_labels(selected, labels_path)
    _write_label_jsonl(labels, out / "scoring_labels.jsonl")

    dynamic_runtime = None
    autonomous_dynamic = None
    agent_base_url = None
    dynamic_judges = {"eg_router", "eg_evidence_survey"}
    if any(item in dynamic_judges for item in judge_ids):
        if budget_seconds < 300:
            raise ValueError("autonomous dynamic EG requires budget_seconds >= 300")
        pins = Path(repo_pins_path)
        if not pins.is_file():
            raise ValueError(f"trusted repo pin file does not exist: {pins}")
        agent_base_url, agent_api_key = resolve_openai_compatible_endpoint(
            model=agent_model,
            base_url=base_url,
        )
        dynamic_runtime = AutonomousDynamicRuntime(
            records={record.id: record for record in selected},
            materializations=materializations_by_submission,
            repo_pins_path=pins,
            artifact_root=out / "dynamic",
            model_id=agent_model,
            model_base_url=agent_base_url,
            budget_s=budget_seconds,
            verifier=AutonomousDynamicVerifier(
                explorer=E2BSandboxAgentExplorer(
                    base_url=agent_base_url,
                    api_key=agent_api_key,
                ),
                budget_s=budget_seconds,
            ),
        )
        autonomous_dynamic = AutonomousDynamicBaseline(dynamic_runtime)

    split_path = out / "split_manifest.json"
    split_path.write_text(split_manifest.model_dump_json(indent=2), encoding="utf-8")

    metrics_by_judge: dict[str, MetricsReport] = {}
    judge_infos: list[JudgeRunInfo] = []
    for judge_id in judge_ids:
        judge = make_judge(
            judge_id,
            model_id=model_id,
            base_url=base_url,
            backend=backend,
            autonomous_dynamic=autonomous_dynamic,
        )
        rows = list(run(judge, submissions))
        rows_path = out / f"{canonical_split}__{judge_id}.jsonl"
        metrics_path = out / f"{canonical_split}__{judge_id}.metrics.json"
        write_jsonl(rows, rows_path)
        metrics = compute_metrics(
            rows,
            labels,
            records=selected,
            repo_status_by_submission=repo_status,
        )
        metrics_path.write_text(metrics.model_dump_json(indent=2), encoding="utf-8")
        metrics_by_judge[judge_id] = metrics
        judge_infos.append(
            JudgeRunInfo(
                judge_id=judge.id,
                backbone_id=judge.backbone_id,
                prompt_hash=_prompt_hash(judge),
                rows_path=str(rows_path),
                metrics_path=str(metrics_path),
                row_count=len(rows),
            )
        )

    if dynamic_runtime is not None:
        dynamic_runtime.write_summary(out / "dynamic_summary.jsonl")

    manifest = RunManifest(
        dataset_path=str(dataset),
        dataset_hash=sha256_file(dataset),
        split_name=split_name,
        canonical_split=canonical_split,
        split_hash=split_manifest_hash(split_manifest),
        seed=seed,
        model_id=model_id,
        base_url=base_url,
        dynamic_verifier=(
            "autonomous_e2b_agent_pristine" if dynamic_runtime is not None else "disabled"
        ),
        agent_model=agent_model if dynamic_runtime is not None else None,
        agent_base_url=agent_base_url,
        dynamic_budget_seconds=budget_seconds if dynamic_runtime is not None else None,
        repo_pins_path=str(repo_pins_path) if dynamic_runtime is not None else None,
        repo_pins_hash=(
            sha256_file(repo_pins_path)
            if dynamic_runtime is not None and Path(repo_pins_path).is_file()
            else None
        ),
        submission_ids=requested_ids,
        clone_repos=clone_repos,
        repo_cache_dir=str(repo_cache_dir),
        out_dir=str(out),
        git_commit=git_commit(),
        created_at_utc=datetime.now(timezone.utc).isoformat(),
        python=platform.python_version(),
        package_versions=package_versions(("pydantic", "openai", "pytest", "e2b", "openai-agents")),
        command_args=command_args or {},
        **label_info,
        judges=tuple(judge_infos),
    )
    (out / "run_manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    return ExperimentResult(
        manifest=manifest,
        split_manifest=split_manifest,
        metrics=metrics_by_judge,
    )


def _scoring_labels(
    selected: list[RealLabeledRecord],
    labels_path: str | Path | None,
) -> tuple[list[ClaimLabel], dict[str, Any]]:
    """Resolve scoring labels without exposing them to any judge input."""
    expected_claims = {record.claim.id for record in selected}
    expected_submissions = {record.id for record in selected}
    if labels_path is None:
        labels = [record.label for record in selected]
        return labels, {
            "scoring_labels_path": None,
            "scoring_labels_hash": None,
            "scoring_label_status": "legacy_development_labels",
            "scoring_annotator_ids": (),
            "scoring_label_counts": dict(
                sorted(Counter(label.verdict.value for label in labels).items())
            ),
            "formal_gold": False,
            "publication_eligible": False,
        }

    source = Path(labels_path)
    labels = load_completed_annotations(source)
    label_claims = {label.claim_id for label in labels}
    label_submissions = {label.submission_id for label in labels}
    if len(label_claims) != len(labels):
        raise ValueError("scoring labels contain duplicate claim ids")
    if label_claims != expected_claims:
        raise ValueError(
            "scoring labels do not match the selected split; "
            f"missing={sorted(expected_claims - label_claims)}, "
            f"extra={sorted(label_claims - expected_claims)}"
        )
    if label_submissions != expected_submissions:
        raise ValueError("scoring-label submission ids do not match the selected split")
    annotators = tuple(sorted({label.annotator_id for label in labels if label.annotator_id}))
    if len(annotators) != 1:
        raise ValueError("a provisional scoring file must contain exactly one annotator id")
    by_claim = {label.claim_id: label for label in labels}
    ordered = [by_claim[record.claim.id] for record in selected]
    return ordered, {
        "scoring_labels_path": str(source),
        "scoring_labels_hash": sha256_file(source),
        "scoring_label_status": "single_rater_provisional",
        "scoring_annotator_ids": annotators,
        "scoring_label_counts": dict(
            sorted(Counter(label.verdict.value for label in ordered).items())
        ),
        "formal_gold": False,
        "publication_eligible": False,
    }


def _write_label_jsonl(labels: list[ClaimLabel], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for label in labels:
            stream.write(label.model_dump_json() + "\n")


def experiment_submission(
    record: ExperimentRecord,
    *,
    repo_path: str | None,
    repo_paths: tuple[str, ...] = (),
    repo_status: str,
    split: str,
    project_page_text: str | None = None,
    label_source: str = "real_labeled_markdown",
) -> Submission:
    """Create a baseline input without leaking human evidence text into README."""
    pitch = project_page_text or "\n".join(
        (
            f"Project: {record.project}",
            f"Event: {record.event}",
            f"Claimed dependency clues: {record.dependency_clues}",
        )
    )
    readme = read_repo_readme(repo_path)
    return Submission(
        id=record.id,
        pitch=pitch,
        readme=readme,
        repo_path=repo_path,
        claims=(record.claim,),
        meta={
            "source": record.source,
            "project": record.project,
            "event": record.event,
            "award_status": record.award_status,
            "project_url": record.project_url,
            "project_page_loaded": bool(project_page_text),
            "repo_url": record.repo_url,
            "repo_status": repo_status,
            "repo_paths": list(repo_paths),
            "readme_loaded": bool(readme),
            "split": split,
            "label_source": label_source,
        },
    )


def read_repo_readme(repo_path: str | None, *, max_chars: int = README_MAX_CHARS) -> str:
    """Read the root README from a cloned repo without using human label evidence."""
    if not repo_path:
        return ""
    root = Path(repo_path)
    if not root.is_dir():
        return ""
    candidates = sorted(
        (
            path
            for path in root.iterdir()
            if path.is_file() and path.name.lower().startswith("readme")
        ),
        key=_readme_priority,
    )
    if not candidates:
        return ""
    path = candidates[0]
    text = path.read_text(encoding="utf-8", errors="replace")
    if len(text) > max_chars:
        text = text[:max_chars] + "\n\n[README truncated]"
    return f"[{path.name}]\n{text}"


def _readme_priority(path: Path) -> tuple[int, str]:
    name = path.name.lower()
    preferred = {
        "readme.md": 0,
        "readme.mdx": 1,
        "readme.rst": 2,
        "readme.txt": 3,
        "readme": 4,
    }
    return preferred.get(name, 10), name


def load_result_jsonl(path: str | Path) -> list[ResultRow]:
    return [
        ResultRow.from_jsonl(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_commit() -> str | None:
    proc = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        check=False,
        capture_output=True,
        text=True,
    )
    return proc.stdout.strip() if proc.returncode == 0 else None


def package_versions(names: tuple[str, ...]) -> dict[str, str]:
    versions: dict[str, str] = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    return versions


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run real-186 benchmark baselines")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--split", default="dev")
    parser.add_argument("--judge", action="append", dest="judges", default=[])
    parser.add_argument("--out-dir", default="runs/p0")
    parser.add_argument("--repo-cache-dir", default=".cache/repos")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--agent-model", default=DEFAULT_AGENT_MODEL)
    parser.add_argument("--budget-seconds", type=int, default=600)
    parser.add_argument("--repo-pins", default="dataset/repo_pins_v1.jsonl")
    parser.add_argument("--submission-id", action="append", dest="submission_ids", default=[])
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--env-file", default=".env")
    parser.add_argument(
        "--labels-md",
        default=None,
        help="complete single-rater Markdown used as provisional scoring labels",
    )
    parser.add_argument("--no-clone", action="store_true")
    args = parser.parse_args(argv)
    loaded_env = load_dotenv(args.env_file)
    judge_ids = tuple(args.judges or ["static_linter"])
    if (
        any(item in {"eg_router", "eg_evidence_survey"} for item in judge_ids)
        and args.budget_seconds < 300
    ):
        parser.error("autonomous dynamic EG requires --budget-seconds >= 300")
    run_experiment(
        dataset_path=args.dataset,
        split_name=args.split,
        judge_ids=judge_ids,
        out_dir=args.out_dir,
        repo_cache_dir=args.repo_cache_dir,
        seed=args.seed,
        model_id=args.model_id,
        base_url=args.base_url,
        clone_repos=not args.no_clone,
        labels_path=args.labels_md,
        agent_model=args.agent_model,
        budget_seconds=args.budget_seconds,
        repo_pins_path=args.repo_pins,
        submission_ids=tuple(args.submission_ids),
        command_args={**vars(args), "loaded_env_keys": sorted(loaded_env)},
    )
    print(json.dumps({"out_dir": args.out_dir, "judges": judge_ids}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
