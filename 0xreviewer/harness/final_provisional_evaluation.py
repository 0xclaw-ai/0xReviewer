"""Run and score the frozen Final-151 cohorts with explicitly provisional labels.

Prediction generation never accepts a label path. This command is intentionally separate from
formal gold: a single completed human table can be scored for diagnostics, but it cannot create a
second annotator, Cohen's kappa, adjudication, or publication-eligible results.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import threading
from typing import Any, Sequence

from ..agentic.dynamic_agent import E2BSandboxAgentExplorer
from ..agentic.dynamic_reviewer import AutonomousDynamicVerifier
from ..baselines.autonomous_dynamic import AutonomousDynamicBaseline, AutonomousDynamicRuntime
from ..baselines.eg_router import EGRouterBaseline
from ..baselines.evidence_survey import EvidenceSurveyBaseline
from ..bench.annotation import load_completed_annotations, validate_annotation_markdown
from ..bench.prediction_manifest import PredictionRecord, load_prediction_manifest
from ..bench.real_labeled import RealLabeledRecord, load_real_labeled_markdown
from ..bench.repos import (
    RepoMaterialization,
    first_available_repo_paths,
    materialize_pinned_repos_for_records,
    repo_status_by_submission,
)
from ..claims.recorded_evidence_query import RecordedEvidenceQueryPlanner
from .backends import OpenAIBackend, resolve_openai_compatible_endpoint
from .credible_metrics import wilson_interval
from .env import load_dotenv
from .experiment import experiment_submission, make_judge
from .final_adjudication import validate_adjudicated_scoring_inputs
from .runner import _prompt_hash, run
from ..rubric import ClaimLabel
from ..schema import Evidence, EvidenceKind, ResultRow, Submission, Verdict


METHOD_TO_JUDGE = {
    "always_sup": "always_sup",
    "deepseek_text_only": "t1_text_llm",
    "deepseek_readonly_agent": "t3_readonly_agent",
    "agent_as_a_judge_full_repository": "agent_as_judge_full_repository",
    "codevisionary_full_repository": "codevisionary_full_repository",
    "cmu_paper_reviewer_cem_adapter": "cmu_paper_reviewer_cem_adapter",
    "pure_eg_router": "eg_router",
    "0xreviewer_evidence_survey": "eg_evidence_survey",
}
COHORTS = ("prevalence", "accuracy")
SCHEMA_VERSION = "final-151-single-rater-provisional-v1"
CHECKPOINT_SCHEMA_VERSION = "prediction-checkpoint-envelope-v1"
REPOSITORY_METHODS = frozenset(
    {
        "deepseek_readonly_agent",
        "agent_as_a_judge_full_repository",
        "codevisionary_full_repository",
        "cmu_paper_reviewer_cem_adapter",
        "pure_eg_router",
        "0xreviewer_evidence_survey",
    }
)
PredictionInputRecord = RealLabeledRecord | PredictionRecord


def run_final_dynamic(
    *,
    dataset_path: str | Path,
    assignments_path: str | Path,
    repo_pins_path: str | Path,
    availability_manifest_path: str | Path,
    out_dir: str | Path,
    repo_cache_dir: str | Path,
    repo_fallback_cache_dir: str | Path | None = None,
    checkpoint_root: str | Path | None = None,
    model: str,
    base_url: str | None,
    budget_seconds: int = 300,
    retry_agent_failures: bool = False,
    workers: int = 1,
) -> dict[str, Any]:
    """Run autonomous E2B discovery plus deterministic pristine replay on Final-151."""

    from .submission_time_pins import load_cohort_repository_availability

    if budget_seconds < 300:
        raise ValueError("dynamic per-project budget must be at least 300 seconds")
    records = load_real_labeled_markdown(dataset_path)
    selected_by_cohort = _select_records(records, _read_jsonl(assignments_path))
    selected = [record for cohort in COHORTS for record in selected_by_cohort[cohort]]
    availability_path = Path(availability_manifest_path).resolve()
    _manifest, availability_rows = load_cohort_repository_availability(
        manifest_path=availability_path,
        workspace_root=availability_path.parents[5],
    )
    unavailable = {
        str(row["submission_id"])
        for row in availability_rows
        if row["repository_status"] == "unavailable_submission_time"
    }
    materializations = materialize_pinned_repos_for_records(
        selected,
        repo_cache_dir,
        repo_pins_path=repo_pins_path,
        fallback_cache_dir=repo_fallback_cache_dir,
        unavailable_submission_ids=unavailable,
        snapshot_policy="execution",
    )
    materialization_failures = _validate_materializations(selected, materializations, unavailable)
    runtime_unavailable = set(materialization_failures)
    submissions = _submissions(selected, materializations)
    by_submission = {
        record.id: tuple(item for item in materializations if item.submission_id == record.id)
        for record in selected
    }
    resolved_base_url, api_key = resolve_openai_compatible_endpoint(
        model=model,
        base_url=base_url,
    )
    output = Path(out_dir)
    artifact_root = output / "dynamic"
    runtime = AutonomousDynamicRuntime(
        records={record.id: record for record in selected},
        materializations=by_submission,
        repo_pins_path=Path(repo_pins_path),
        artifact_root=artifact_root,
        model_id=model,
        model_base_url=resolved_base_url,
        budget_s=budget_seconds,
        verifier=AutonomousDynamicVerifier(
            explorer=E2BSandboxAgentExplorer(base_url=resolved_base_url, api_key=api_key),
            budget_s=budget_seconds,
        ),
    )
    baseline = AutonomousDynamicBaseline(runtime)
    checkpoint_fingerprint = _checkpoint_fingerprint(
        kind="dynamic_e2b",
        files={
            "dataset": dataset_path,
            "assignments": assignments_path,
            "repo_pins": repo_pins_path,
            "repository_availability": availability_manifest_path,
        },
        settings={
            "model": model,
            "base_url": resolved_base_url,
            "budget_seconds": budget_seconds,
        },
    )
    checkpoint_base = Path(checkpoint_root) if checkpoint_root else output / "checkpoints"
    checkpoint = checkpoint_base / checkpoint_fingerprint / "dynamic_e2b__all.jsonl"
    cached = _checkpoint_rows(checkpoint, expected_fingerprint=checkpoint_fingerprint)
    if retry_agent_failures:
        for submission_id in tuple(cached):
            review_path = artifact_root / submission_id / "review.json"
            if not review_path.is_file():
                continue
            status = json.loads(review_path.read_text(encoding="utf-8")).get("status")
            if status in {"agent_failed", "adapter_failed", "retry_failed"}:
                cached.pop(submission_id)
    pending = [record for record in selected if record.id not in cached]

    def evaluate(record: RealLabeledRecord) -> tuple[RealLabeledRecord, dict[str, Any], str]:
        if record.id in unavailable or record.id in runtime_unavailable:
            detail = (
                "verified submission-time repository unavailable"
                if record.id in unavailable
                else "pinned repository could not be represented as a complete local snapshot"
            )
            result = ResultRow(
                submission_id=record.id,
                claim_id=record.claim.id,
                judge_id=baseline.id,
                backbone_id=baseline.backbone_id,
                prompt_hash="dynamic-agent+deterministic-pristine-replay-v1",
                verdict=Verdict.INC,
                rung="repository-availability",
                evidence=(
                    Evidence(
                        kind=EvidenceKind.DYNAMIC,
                        pointer="submission_time_repository",
                        detail=detail,
                    ),
                ),
                rationale=detail,
            )
        else:
            result = next(run(baseline, (submissions[record.id],)))
        payload = result.model_dump(mode="json")
        payload["method_id"] = "dynamic_e2b"
        payload["runtime_error_type"] = None
        review = runtime._reviews.get(record.id)  # noqa: SLF001 - receipt-only status access
        review_status = review.status if review is not None else "repository_unavailable"
        return record, payload, review_status

    completed = len(cached)
    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        futures = {executor.submit(evaluate, record): record.id for record in pending}
        for future in as_completed(futures):
            record, payload, review_status = future.result()
            completed += 1
            cached[record.id] = payload
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            with checkpoint.open("a", encoding="utf-8", newline="\n") as stream:
                stream.write(
                    json.dumps(
                        {
                            "schema_version": CHECKPOINT_SCHEMA_VERSION,
                            "fingerprint": checkpoint_fingerprint,
                            "row": payload,
                        },
                        ensure_ascii=False,
                        sort_keys=True,
                    )
                    + "\n"
                )
            print(
                json.dumps(
                    {
                        "status": "dynamic_progress",
                        "completed": completed,
                        "total": len(selected),
                        "submission_id": record.id,
                        "review_status": review_status,
                        "verdict": payload["verdict"],
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
    if set(cached) != {record.id for record in selected}:
        raise ValueError("dynamic checkpoint does not exactly cover Final-151")
    rows = [cached[record.id] for record in selected]
    output.mkdir(parents=True, exist_ok=True)
    rows_path = output / "dynamic_e2b__all.jsonl"
    _write_prediction_rows(rows_path, rows)
    _write_complete_dynamic_summary(
        output / "dynamic_summary.jsonl",
        selected,
        rows,
        artifact_root=artifact_root,
        unavailable=unavailable,
    )
    review_statuses = Counter()
    for record in selected:
        review_path = artifact_root / record.id / "review.json"
        if review_path.is_file():
            review_statuses[json.loads(review_path.read_text(encoding="utf-8"))["status"]] += 1
        elif record.id in unavailable:
            review_statuses["repository_unavailable"] += 1
        elif record.id in cached:
            review_statuses["checkpoint_reused"] += 1
    receipt = {
        "schema_version": "final-151-dynamic-e2b-receipt-v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": model,
        "base_url": resolved_base_url,
        "budget_seconds_per_project": budget_seconds,
        "workers": max(1, workers),
        "prediction_path": rows_path.relative_to(output).as_posix(),
        "prediction_sha256": _sha256(rows_path),
        "prediction_counts": dict(sorted(Counter(row["verdict"] for row in rows).items())),
        "review_status_counts": dict(sorted(review_statuses.items())),
        "repository_unavailable_submission_ids": sorted(unavailable),
        "repository_fallback_cache_used": repo_fallback_cache_dir is not None,
        "runtime_snapshot_unavailable_submission_ids": sorted(runtime_unavailable),
        "runtime_snapshot_failures": materialization_failures,
        "checkpoint_fingerprint": checkpoint_fingerprint,
        "agent_proposes_recipes_only": True,
        "verdict_source": "deterministic pristine replay",
        "formal_gold": False,
        "publication_eligible": False,
    }
    receipt["receipt_sha256"] = _canonical_sha256(receipt)
    _write_json(output / "dynamic_receipt.json", receipt)
    return receipt


def score_dynamic_single_rater(
    *, labels_path: str | Path, predictions_path: str | Path, out_path: str | Path
) -> dict[str, Any]:
    labels = load_completed_annotations(labels_path)
    if len(labels) != 151 or len({label.annotator_id for label in labels}) != 1:
        raise ValueError("dynamic provisional scoring requires one complete Final-151 rater")
    rows = _load_prediction_rows(Path(predictions_path))
    if len(rows) != 151:
        raise ValueError("dynamic predictions must contain exactly 151 rows")
    report = _score_rows(rows, labels)
    report.update(
        {
            "schema_version": "final-151-dynamic-single-rater-provisional-v1",
            "label_status": "single_human_provisional",
            "ai_second_rater_used": False,
            "formal_gold": False,
            "publication_eligible": False,
        }
    )
    _write_json(Path(out_path), report)
    return report


def prepare_dynamic_gate_source(
    *, predictions_dir: str | Path, out_path: str | Path
) -> dict[str, Any]:
    """Merge the two frozen evidence-survey cohort files into strict ResultRow JSONL."""

    root = Path(predictions_dir)
    rows = [
        row
        for cohort in COHORTS
        for row in _load_prediction_rows(root / f"0xreviewer_evidence_survey__{cohort}.jsonl")
    ]
    if len(rows) != 151 or len({row.submission_id for row in rows}) != 151:
        raise ValueError("dynamic gate source must cover exactly 151 unique projects")
    destination = Path(out_path)
    _write_prediction_rows(
        destination,
        [row.model_dump(mode="json") for row in rows],
    )
    return {
        "rows": len(rows),
        "out": str(destination),
        "sha256": _sha256(destination),
    }


def run_final_predictions(
    *,
    dataset_path: str | Path | None = None,
    prediction_manifest_path: str | Path | None = None,
    assignments_path: str | Path,
    method_config_path: str | Path,
    repo_pins_path: str | Path,
    availability_manifest_path: str | Path,
    out_dir: str | Path,
    repo_cache_dir: str | Path,
    repo_fallback_cache_dir: str | Path | None = None,
    checkpoint_root: str | Path | None = None,
    evidence_query_replay_paths: Sequence[str | Path] = (),
    methods: Sequence[str] = tuple(METHOD_TO_JUDGE),
    workers: int = 8,
    clone_workers: int = 8,
) -> dict[str, Any]:
    """Generate exact pinned predictions without loading any scoring-label artifact."""

    from .submission_time_pins import load_cohort_repository_availability

    requested = tuple(dict.fromkeys(methods))
    unknown = set(requested) - set(METHOD_TO_JUDGE)
    if unknown:
        raise ValueError(f"unknown final method IDs: {sorted(unknown)}")
    config = json.loads(Path(method_config_path).read_text(encoding="utf-8"))
    configured = {item["method_id"] for item in config.get("methods", [])}
    if configured != set(METHOD_TO_JUDGE):
        raise ValueError(
            "frozen method config does not match the implemented final method registry"
        )
    llm_config = config["llm_backbone"]
    model = str(llm_config["model"])
    base_url = str(llm_config["base_url"])
    temperature = float(llm_config.get("temperature", 0.0))
    timeout_seconds = float(llm_config.get("request_timeout_seconds", 30.0))
    max_retries = int(llm_config.get("max_retries", 0))
    thinking = str(llm_config.get("thinking", "disabled"))
    if temperature != 0.0 or timeout_seconds != 30.0 or max_retries != 0:
        raise ValueError(
            "Final reviewer-v1 plumbing must use temperature=0, timeout=30 seconds, retries=0"
        )
    if thinking != "disabled":
        raise ValueError("Final reviewer-v1 plumbing must disable thinking")
    if (dataset_path is None) == (prediction_manifest_path is None):
        raise ValueError(
            "prediction requires exactly one of dataset_path or prediction_manifest_path"
        )
    label_free_input = prediction_manifest_path is not None
    records: list[PredictionInputRecord] = (
        load_prediction_manifest(prediction_manifest_path)
        if prediction_manifest_path is not None
        else load_real_labeled_markdown(dataset_path)  # type: ignore[arg-type]
    )
    assignments = _read_jsonl(assignments_path)
    selected_by_cohort = _select_records(records, assignments)
    availability_manifest, availability_rows = load_cohort_repository_availability(
        manifest_path=availability_manifest_path,
        workspace_root=Path(availability_manifest_path).resolve().parents[5],
    )
    availability_by_id = {row["submission_id"]: row for row in availability_rows}
    selected = [record for cohort in COHORTS for record in selected_by_cohort[cohort]]
    expected_ids = {record.id for record in selected}
    if set(availability_by_id) != expected_ids:
        raise ValueError("repository availability does not exactly cover Final-151")
    unavailable = {
        submission_id
        for submission_id, row in availability_by_id.items()
        if row["repository_status"] == "unavailable_submission_time"
    }
    materializations = materialize_pinned_repos_for_records(
        selected,
        repo_cache_dir,
        repo_pins_path=repo_pins_path,
        fallback_cache_dir=repo_fallback_cache_dir,
        unavailable_submission_ids=unavailable,
        workers=clone_workers,
        snapshot_policy="static",
    )
    materialization_failures = _validate_materializations(selected, materializations, unavailable)
    runtime_unavailable = set(materialization_failures)
    submissions = _submissions(selected, materializations)
    out = Path(out_dir)
    predictions_dir = out / "predictions"
    predictions_dir.mkdir(parents=True, exist_ok=True)
    recorded_planner = (
        RecordedEvidenceQueryPlanner.from_prediction_paths(evidence_query_replay_paths)
        if evidence_query_replay_paths
        else None
    )
    fingerprint_files: dict[str, str | Path] = {
        "assignments": assignments_path,
        "method_config": method_config_path,
        "repo_pins": repo_pins_path,
        "repository_availability": availability_manifest_path,
    }
    if prediction_manifest_path is not None:
        fingerprint_files["prediction_manifest"] = prediction_manifest_path
    elif dataset_path is not None:
        fingerprint_files["dataset"] = dataset_path
    fingerprint_files.update(
        {
            f"evidence_query_replay_{index}": path
            for index, path in enumerate(evidence_query_replay_paths)
        }
    )
    checkpoint_fingerprint = _checkpoint_fingerprint(
        kind="final_predictions",
        files=fingerprint_files,
        settings={
            "methods": requested,
            "model": model,
            "base_url": base_url,
            "temperature": temperature,
            "thinking": thinking,
            "request_timeout_seconds": timeout_seconds,
            "max_retries": max_retries,
        },
    )
    checkpoint_base = Path(checkpoint_root) if checkpoint_root else out / "checkpoints"
    checkpoint_dir = checkpoint_base / checkpoint_fingerprint
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    method_receipts: list[dict[str, Any]] = []
    for method_id in requested:
        for cohort in COHORTS:
            cohort_records = selected_by_cohort[cohort]
            path = predictions_dir / f"{method_id}__{cohort}.jsonl"
            checkpoint = checkpoint_dir / f"{method_id}__{cohort}.jsonl"
            rows, receipt = _run_method_cohort(
                method_id=method_id,
                records=cohort_records,
                submissions=submissions,
                availability_by_id=availability_by_id,
                model=model,
                base_url=base_url,
                temperature=temperature,
                timeout_seconds=timeout_seconds,
                max_retries=max_retries,
                thinking=thinking,
                workers=workers,
                checkpoint_path=checkpoint,
                checkpoint_fingerprint=checkpoint_fingerprint,
                runtime_unavailable_ids=runtime_unavailable,
                recorded_planner=recorded_planner,
            )
            _write_prediction_rows(path, rows)
            receipt.update(
                {
                    "cohort": cohort,
                    "path": path.relative_to(out).as_posix(),
                    "sha256": _sha256(path),
                    "row_count": len(rows),
                }
            )
            method_receipts.append(receipt)
            print(
                json.dumps(
                    {
                        "status": "prediction_complete",
                        "method_id": method_id,
                        "cohort": cohort,
                        "rows": len(rows),
                    },
                    sort_keys=True,
                ),
                flush=True,
            )

    status_counts = Counter(item.status for item in materializations)
    receipt = {
        "schema_version": "final-151-prediction-receipt-v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "prediction_protocol": SCHEMA_VERSION,
        "formal_label_accessed_before_prediction": True,
        "reason_not_formal": (
            "the completed single-rater table was delivered before this prediction execution; "
            "method code and configuration were frozen, but the strict ordering claim is unavailable"
        ),
        "formal_gold": False,
        "publication_eligible": False,
        "scoring_policy": config.get(
            "scoring_policy",
            {
                "enabled": True,
                "ground_truth_status": "not_declared_by_prediction_config",
            },
        ),
        "dataset_sha256": _sha256(dataset_path) if dataset_path is not None else None,
        "prediction_manifest_sha256": (
            _sha256(prediction_manifest_path) if prediction_manifest_path is not None else None
        ),
        "prediction_input_schema": (
            "label-free-prediction-record-v1"
            if label_free_input
            else "legacy-label-bearing-markdown"
        ),
        "label_artifact_loaded_by_prediction_process": not label_free_input,
        "assignments_sha256": _sha256(assignments_path),
        "method_config_sha256": _sha256(method_config_path),
        "repo_pins_sha256": _sha256(repo_pins_path),
        "repository_availability_manifest_sha256": availability_manifest["manifest_sha256"],
        "repository_unavailable_submission_ids": sorted(unavailable),
        "repository_fallback_cache_used": repo_fallback_cache_dir is not None,
        "runtime_snapshot_unavailable_submission_ids": sorted(runtime_unavailable),
        "runtime_snapshot_failures": materialization_failures,
        "checkpoint_fingerprint": checkpoint_fingerprint,
        "evidence_query_mode": (
            "recorded_label_free_atom_alias_replay"
            if recorded_planner is not None
            else "live_llm_query_planning"
        ),
        "llm_plumbing": {
            "requested_model": model,
            "base_url": base_url,
            "temperature": temperature,
            "thinking": thinking,
            "request_timeout_seconds": timeout_seconds,
            "max_retries": max_retries,
        },
        "evidence_query_replay_source_sha256": (
            recorded_planner.source_hashes if recorded_planner is not None else {}
        ),
        "missing_repository_projects_removed": False,
        "materialization_status_counts": dict(sorted(status_counts.items())),
        "methods": method_receipts,
    }
    receipt["receipt_sha256"] = _canonical_sha256(receipt)
    _write_json(out / "prediction_receipt.json", receipt)
    _write_materialization_coverage(out / "repository_coverage.json", materializations, out)
    return receipt


def score_single_rater_predictions(
    *,
    labels_path: str | Path,
    dataset_path: str | Path,
    assignments_path: str | Path,
    predictions_dir: str | Path,
    out_dir: str | Path,
    methods: Sequence[str] = tuple(METHOD_TO_JUDGE),
    adjudication_receipt_path: str | Path | None = None,
    ground_truth_audit_path: str | Path | None = None,
) -> dict[str, Any]:
    """Score frozen rows with either single-rater or verified adjudicated provenance."""

    requested = tuple(dict.fromkeys(methods))
    unknown = set(requested) - set(METHOD_TO_JUDGE)
    if unknown:
        raise ValueError(f"unknown final method IDs: {sorted(unknown)}")
    label_source = Path(labels_path)
    validation = validate_annotation_markdown(label_source.read_text(encoding="utf-8"))
    if not validation.complete or validation.total_rows != 151:
        raise ValueError("provisional scoring requires one complete 151-item annotation table")
    labels = load_completed_annotations(label_source)
    annotators = sorted({label.annotator_id for label in labels if label.annotator_id})
    if len(annotators) != 1:
        raise ValueError("single-rater provisional scoring requires exactly one annotator ID")
    adjudicated_inputs: dict[str, Any] | None = None
    if (adjudication_receipt_path is None) != (ground_truth_audit_path is None):
        raise ValueError(
            "adjudicated scoring requires both adjudication and source-audit receipts"
        )
    if adjudication_receipt_path is not None and ground_truth_audit_path is not None:
        adjudicated_inputs = validate_adjudicated_scoring_inputs(
            labels_path=label_source,
            adjudication_receipt_path=adjudication_receipt_path,
            ground_truth_audit_path=ground_truth_audit_path,
        )
        expected_adjudicator = adjudicated_inputs["adjudication"]["adjudicator_id"]
        if annotators != [expected_adjudicator]:
            raise ValueError("adjudicated label annotator does not match its receipt")
    label_by_claim = {label.claim_id: label for label in labels}
    records: list[PredictionInputRecord] = (
        load_prediction_manifest(dataset_path)
        if Path(dataset_path).suffix == ".jsonl"
        else load_real_labeled_markdown(dataset_path)
    )
    selected_by_cohort = _select_records(records, _read_jsonl(assignments_path))
    expected_claims = {
        record.claim.id for cohort in COHORTS for record in selected_by_cohort[cohort]
    }
    if set(label_by_claim) != expected_claims:
        raise ValueError("annotation rows do not exactly match the Final-151 claims")

    prediction_root = Path(predictions_dir)
    output = Path(out_dir)
    output.mkdir(parents=True, exist_ok=True)
    metrics: dict[str, dict[str, Any]] = {}
    all_rows_by_method: dict[str, list[ResultRow]] = {}
    rows_by_cohort: dict[str, dict[str, list[ResultRow]]] = {cohort: {} for cohort in COHORTS}
    for method_id in requested:
        metrics[method_id] = {}
        combined: list[ResultRow] = []
        for cohort in COHORTS:
            rows = _load_prediction_rows(prediction_root / f"{method_id}__{cohort}.jsonl")
            expected = {record.id for record in selected_by_cohort[cohort]}
            if {row.submission_id for row in rows} != expected or len(rows) != len(expected):
                raise ValueError(f"prediction coverage mismatch for {method_id}/{cohort}")
            combined.extend(rows)
            rows_by_cohort[cohort][method_id] = rows
            report = _score_rows(
                rows,
                [label_by_claim[record.claim.id] for record in selected_by_cohort[cohort]],
            )
            metrics[method_id][cohort] = report
            _write_json(output / f"{method_id}__{cohort}.metrics.json", report)
        metrics[method_id]["all"] = _score_rows(
            combined,
            [
                label_by_claim[record.claim.id]
                for cohort in COHORTS
                for record in selected_by_cohort[cohort]
            ],
        )
        all_rows_by_method[method_id] = combined
        _write_json(output / f"{method_id}__all.metrics.json", metrics[method_id]["all"])

    pairwise = _pairwise_mcnemar(all_rows_by_method, label_by_claim)
    pairwise_by_cohort = {
        cohort: _pairwise_mcnemar(rows_by_cohort[cohort], label_by_claim) for cohort in COHORTS
    }
    label_counts_by_cohort = {
        cohort: dict(
            sorted(
                Counter(
                    label_by_claim[record.claim.id].verdict.value
                    for record in selected_by_cohort[cohort]
                ).items()
            )
        )
        for cohort in COHORTS
    }
    prevalence_labels = [
        label_by_claim[record.claim.id] for record in selected_by_cohort["prevalence"]
    ]
    strict_cem_count = sum(label.verdict is Verdict.CEM for label in prevalence_labels)
    inclusive_cem_count = sum(
        label.verdict in {Verdict.CEM, Verdict.PART} for label in prevalence_labels
    )
    is_adjudicated = adjudicated_inputs is not None
    adjudication = adjudicated_inputs["adjudication"] if adjudicated_inputs else None
    source_audit = adjudicated_inputs["source_audit"] if adjudicated_inputs else None
    summary = {
        "schema_version": (
            "final-151-human-adjudicated-score-v1" if is_adjudicated else SCHEMA_VERSION
        ),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "label_status": (
            "two_human_third_human_adjudicated"
            if is_adjudicated
            else "single_human_provisional"
        ),
        "annotator_ids": annotators,
        "source_annotator_ids": (
            adjudication["source_annotator_ids"] if adjudication else []
        ),
        "adjudicator_id": adjudication["adjudicator_id"] if adjudication else None,
        "ai_second_rater_used": False,
        "cohen_kappa": adjudication["verdict_cohen_kappa"] if adjudication else None,
        "formal_gold": is_adjudicated,
        "publication_eligible": is_adjudicated,
        "labels_sha256": _sha256(label_source),
        "adjudication_receipt_sha256": (
            adjudication["receipt_sha256"] if adjudication else None
        ),
        "ground_truth_audit_receipt_sha256": (
            source_audit["receipt_sha256"] if source_audit else None
        ),
        "label_counts_by_cohort": label_counts_by_cohort,
        "prevalence_cohort": {
            "projects": len(prevalence_labels),
            "strict_cem": _estimate(strict_cem_count, len(prevalence_labels)),
            "inclusive_cem_or_part": _estimate(inclusive_cem_count, len(prevalence_labels)),
            "interpretation": (
                "human-adjudicated sample prevalence; not a population prevalence estimate"
                if is_adjudicated
                else "single-rater provisional prevalence; not a population claim"
            ),
        },
        "metrics": metrics,
        "pairwise_exact_mcnemar": pairwise,
        "pairwise_exact_mcnemar_by_cohort": pairwise_by_cohort,
        "formal_blockers": (
            []
            if is_adjudicated
            else [
                "only one real human annotator completed Final-151",
                "no independent second-human annotation or Cohen kappa",
                "no distinct-human adjudication ledger",
                "predictions were executed after the single-rater file was delivered",
            ]
        ),
    }
    summary["result_sha256"] = _canonical_sha256(summary)
    _write_json(output / "comparison.json", summary)
    (output / "comparison.md").write_text(
        _comparison_markdown(summary), encoding="utf-8", newline="\n"
    )
    return summary


def _run_method_cohort(
    *,
    method_id: str,
    records: Sequence[PredictionInputRecord],
    submissions: dict[str, Submission],
    availability_by_id: dict[str, dict[str, Any]],
    model: str,
    base_url: str,
    temperature: float,
    timeout_seconds: float,
    max_retries: int,
    thinking: str,
    workers: int,
    checkpoint_path: Path,
    checkpoint_fingerprint: str,
    runtime_unavailable_ids: set[str],
    recorded_planner: RecordedEvidenceQueryPlanner | None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    backend = None
    if method_id == "0xreviewer_evidence_survey" and recorded_planner is not None:
        backend = recorded_planner.backend
        judge = EvidenceSurveyBaseline(
            backend,
            planner=recorded_planner,  # type: ignore[arg-type]
            router=EGRouterBaseline(),
        )
    else:
        if method_id not in {"always_sup", "pure_eg_router"}:
            backend = OpenAIBackend(
                model,
                base_url=base_url,
                temperature=temperature,
                timeout_s=timeout_seconds,
                max_retries=max_retries,
                thinking=thinking,
            )
        judge = make_judge(
            METHOD_TO_JUDGE[method_id],
            model_id=model,
            base_url=base_url,
            backend=backend,
        )
    cached = _checkpoint_rows(checkpoint_path, expected_fingerprint=checkpoint_fingerprint)
    expected_ids = {record.id for record in records}
    cached = {key: row for key, row in cached.items() if key in expected_ids}
    write_lock = threading.Lock()

    def one(record: PredictionInputRecord) -> dict[str, Any]:
        availability = availability_by_id[record.id]
        frozen_unavailable = method_id in set(availability.get("forced_inc_method_ids", []))
        runtime_unavailable = (
            record.id in runtime_unavailable_ids and method_id in REPOSITORY_METHODS
        )
        if frozen_unavailable or runtime_unavailable:
            detail = (
                "verified submission-time repository unavailable"
                if frozen_unavailable
                else "pinned repository could not be represented as a complete local snapshot"
            )
            result = ResultRow(
                submission_id=record.id,
                claim_id=record.claim.id,
                judge_id=judge.id,
                backbone_id=judge.backbone_id,
                prompt_hash=_prompt_hash(judge),
                verdict=Verdict.INC,
                rung="repository-availability",
                evidence=(
                    Evidence(
                        kind=EvidenceKind.STATIC,
                        pointer="submission_time_repository",
                        detail=detail,
                    ),
                ),
                rationale=detail,
            )
            error_type = None
        else:
            try:
                result = next(run(judge, (submissions[record.id],)))
                error_type = None
            except Exception as exc:
                error_type = type(exc).__name__
                result = ResultRow(
                    submission_id=record.id,
                    claim_id=record.claim.id,
                    judge_id=judge.id,
                    backbone_id=judge.backbone_id,
                    prompt_hash=_prompt_hash(judge),
                    verdict=Verdict.INC,
                    rung="runtime-failure",
                    evidence=(
                        Evidence(
                            kind=EvidenceKind.TEXT,
                            pointer="baseline_runtime",
                            detail=f"{error_type}: prediction failed closed",
                        ),
                    ),
                    rationale=f"{error_type}: prediction failed closed",
                )
        payload = result.model_dump(mode="json")
        payload["method_id"] = method_id
        payload["runtime_error_type"] = error_type
        with write_lock:
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            with checkpoint_path.open("a", encoding="utf-8", newline="\n") as stream:
                stream.write(
                    json.dumps(
                        {
                            "schema_version": CHECKPOINT_SCHEMA_VERSION,
                            "fingerprint": checkpoint_fingerprint,
                            "row": payload,
                        },
                        ensure_ascii=False,
                        sort_keys=True,
                    )
                    + "\n"
                )
        return payload

    pending = [record for record in records if record.id not in cached]
    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        futures = {executor.submit(one, record): record.id for record in pending}
        for future in as_completed(futures):
            row = future.result()
            cached[row["submission_id"]] = row
    if set(cached) != expected_ids:
        raise ValueError(f"checkpoint coverage mismatch for {method_id}")
    rows = [cached[record.id] for record in records]
    error_counts = Counter(
        row["runtime_error_type"] for row in rows if row.get("runtime_error_type")
    )
    response_models = sorted(getattr(backend, "response_models", ())) if backend else []
    request_receipts = (
        sorted(getattr(backend, "request_receipts", ()), key=lambda item: item["call_index"])
        if backend
        else []
    )
    return rows, {
        "method_id": method_id,
        "judge_id": judge.id,
        "backbone_id": judge.backbone_id,
        "prompt_hash": _prompt_hash(judge),
        "provider_response_models": response_models,
        "provider_request_receipts": request_receipts,
        "llm_plumbing": {
            "requested_model": model,
            "temperature": temperature,
            "thinking": thinking,
            "request_timeout_seconds": timeout_seconds,
            "max_retries": max_retries,
        },
        "evidence_query_mode": (
            "recorded_label_free_atom_alias_replay"
            if method_id == "0xreviewer_evidence_survey" and recorded_planner is not None
            else "configured_method_default"
        ),
        "runtime_error_counts": dict(sorted(error_counts.items())),
        "verdict_counts": dict(sorted(Counter(row["verdict"] for row in rows).items())),
    }


def _submissions(
    records: Sequence[PredictionInputRecord],
    materializations: Sequence[RepoMaterialization],
) -> dict[str, Submission]:
    first_paths = first_available_repo_paths(materializations)
    status = repo_status_by_submission(materializations)
    by_submission = {
        record.id: tuple(item for item in materializations if item.submission_id == record.id)
        for record in records
    }
    return {
        record.id: experiment_submission(
            record,
            repo_path=first_paths.get(record.id),
            repo_paths=tuple(
                item.local_path
                for item in by_submission[record.id]
                if item.status == "available" and item.local_path
            ),
            repo_status=status.get(record.id, "unavailable"),
            split="final-151",
            label_source=(
                "prediction_manifest"
                if isinstance(record, PredictionRecord)
                else "real_labeled_markdown"
            ),
        )
        for record in records
    }


def _select_records(
    records: Sequence[PredictionInputRecord], assignments: Sequence[dict[str, Any]]
) -> dict[str, list[PredictionInputRecord]]:
    cohort_by_id = {row["submission_id"]: row["cohort"] for row in assignments}
    selected = {
        cohort: [record for record in records if cohort_by_id.get(record.id) == cohort]
        for cohort in COHORTS
    }
    if len(selected["prevalence"]) != 50 or len(selected["accuracy"]) != 101:
        raise ValueError("frozen Final-151 cohort sizes changed")
    if set(record.id for record in selected["prevalence"]) & set(
        record.id for record in selected["accuracy"]
    ):
        raise ValueError("frozen final cohorts overlap")
    return selected


def _validate_materializations(
    records: Sequence[PredictionInputRecord],
    rows: Sequence[RepoMaterialization],
    unavailable_ids: set[str],
) -> dict[str, list[str | None]]:
    by_id: dict[str, list[RepoMaterialization]] = {}
    for row in rows:
        by_id.setdefault(row.submission_id, []).append(row)
    missing = {record.id for record in records} - set(by_id)
    if missing:
        raise ValueError(f"repository materialization omitted projects: {sorted(missing)}")
    unexpected_failures: dict[str, list[str | None]] = {
        submission_id: [item.error for item in items if item.status != "available"]
        for submission_id, items in by_id.items()
        if submission_id not in unavailable_ids
        and any(item.status != "available" for item in items)
    }
    return dict(sorted(unexpected_failures.items()))


def _score_rows(rows: Sequence[ResultRow], labels: Sequence[ClaimLabel]) -> dict[str, Any]:
    pred = {row.claim_id: row.verdict for row in rows}
    classes = tuple(item.value for item in Verdict)
    confusion = {gold: {guess: 0 for guess in classes} for gold in classes}
    for label in labels:
        confusion[label.verdict.value][pred.get(label.claim_id, Verdict.INC).value] += 1
    total = len(labels)
    exact = sum(confusion[value][value] for value in classes)
    pred_counts = Counter(pred.get(label.claim_id, Verdict.INC).value for label in labels)
    decisive = sum(pred.get(label.claim_id, Verdict.INC) is not Verdict.INC for label in labels)
    selective_correct = sum(
        pred.get(label.claim_id, Verdict.INC) is label.verdict
        and pred.get(label.claim_id, Verdict.INC) is not Verdict.INC
        for label in labels
    )
    strict = _binary_metrics(labels, pred, {Verdict.CEM})
    inclusive = _binary_metrics(labels, pred, {Verdict.CEM, Verdict.PART})
    return {
        "total": total,
        "gold_counts": dict(sorted(Counter(label.verdict.value for label in labels).items())),
        "prediction_counts": dict(sorted(pred_counts.items())),
        "confusion": confusion,
        "exact_correct": exact,
        "exact_accuracy": _estimate(exact, total),
        "non_inc_coverage": _estimate(decisive, total),
        "selective_exact_accuracy": _estimate(selective_correct, decisive),
        "macro_f1": _macro_f1(confusion),
        "strict_cem": strict,
        "inclusive_cem_or_part": inclusive,
    }


def _binary_metrics(
    labels: Sequence[ClaimLabel], pred: dict[str, Verdict], positives: set[Verdict]
) -> dict[str, Any]:
    tp = fp = tn = fn = 0
    for label in labels:
        gold_positive = label.verdict in positives
        pred_positive = pred.get(label.claim_id, Verdict.INC) in positives
        if gold_positive and pred_positive:
            tp += 1
        elif pred_positive:
            fp += 1
        elif gold_positive:
            fn += 1
        else:
            tn += 1
    precision = _estimate(tp, tp + fp)
    recall = _estimate(tp, tp + fn)
    false_positive_rate = _estimate(fp, fp + tn)
    p = precision["value"]
    r = recall["value"]
    f1 = 0.0 if p is None or r is None or p + r == 0 else 2 * p * r / (p + r)
    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "false_positive_rate": false_positive_rate,
    }


def _macro_f1(confusion: dict[str, dict[str, int]]) -> float:
    scores: list[float] = []
    for label in confusion:
        tp = confusion[label][label]
        support = sum(confusion[label].values())
        predicted = sum(confusion[gold][label] for gold in confusion)
        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else 0.0
        scores.append(
            0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
        )
    return sum(scores) / len(scores) if scores else 0.0


def _estimate(numerator: int, denominator: int) -> dict[str, Any]:
    if denominator == 0:
        return {"numerator": numerator, "denominator": denominator, "value": None, "wilson95": None}
    interval = wilson_interval(numerator, denominator)
    return {
        "numerator": numerator,
        "denominator": denominator,
        "value": numerator / denominator,
        "wilson95": {"low": interval.low, "high": interval.high},
    }


def _pairwise_mcnemar(
    rows_by_method: dict[str, list[ResultRow]], labels: dict[str, ClaimLabel]
) -> list[dict[str, Any]]:
    claim_sets = {method: {row.claim_id for row in rows} for method, rows in rows_by_method.items()}
    if not claim_sets:
        return []
    first_claims = next(iter(claim_sets.values()))
    if any(claims != first_claims for claims in claim_sets.values()):
        raise ValueError("paired McNemar inputs must cover identical claim IDs")
    if not first_claims <= set(labels):
        raise ValueError("paired McNemar inputs contain claims without labels")
    correctness = {
        method: {row.claim_id: row.verdict is labels[row.claim_id].verdict for row in rows}
        for method, rows in rows_by_method.items()
    }
    methods = tuple(rows_by_method)
    results: list[dict[str, Any]] = []
    for left_index, left in enumerate(methods):
        for right in methods[left_index + 1 :]:
            left_only = right_only = both_correct = both_wrong = 0
            for claim_id in sorted(first_claims):
                a = correctness[left][claim_id]
                b = correctness[right][claim_id]
                if a and b:
                    both_correct += 1
                elif a:
                    left_only += 1
                elif b:
                    right_only += 1
                else:
                    both_wrong += 1
            discordant = left_only + right_only
            if discordant:
                tail = sum(
                    math.comb(discordant, value) for value in range(min(left_only, right_only) + 1)
                ) / (2**discordant)
                p_value = min(1.0, 2.0 * tail)
            else:
                p_value = 1.0
            results.append(
                {
                    "first": left,
                    "second": right,
                    "both_correct": both_correct,
                    "first_only_correct": left_only,
                    "second_only_correct": right_only,
                    "both_wrong": both_wrong,
                    "discordant": discordant,
                    "p_value_two_sided": p_value,
                }
            )
    return results


def _comparison_markdown(summary: dict[str, Any]) -> str:
    is_adjudicated = summary["formal_gold"]
    lines = [
        (
            "# Final-151 distinct-human adjudicated results"
            if is_adjudicated
            else "# Final-151 single-human provisional results"
        ),
        "",
        (
            "> Two independent human annotations plus a distinct human adjudicator; "
            "predictions remained label-free."
            if is_adjudicated
            else "> Not formal gold: one human rater, no kappa, no adjudication."
        ),
        "",
        "## Primary accuracy cohort (101 projects)",
        "",
    ]
    _append_metric_table(lines, summary, cohort="accuracy")
    lines.extend(("", "## All 151 projects (secondary descriptive aggregation)", ""))
    _append_metric_table(lines, summary, cohort="all")
    if summary["formal_blockers"]:
        lines.extend(("", "Formal blockers:", ""))
        lines.extend(f"- {item}" for item in summary["formal_blockers"])
    return "\n".join(lines) + "\n"


def _append_metric_table(lines: list[str], summary: dict[str, Any], *, cohort: str) -> None:
    lines.extend(
        (
            "| Method | Exact | Macro F1 | Coverage | CEM P | CEM R | CEM F1 | False-CEM |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        )
    )
    for method, cohorts in summary["metrics"].items():
        report = cohorts[cohort]
        strict = report["strict_cem"]
        lines.append(
            f"| {method} | {report['exact_accuracy']['value']:.3f} | "
            f"{report['macro_f1']:.3f} | {report['non_inc_coverage']['value']:.3f} | "
            f"{_fmt(strict['precision']['value'])} | {_fmt(strict['recall']['value'])} | "
            f"{strict['f1']:.3f} | {_fmt(strict['false_positive_rate']['value'])} |"
        )


def _fmt(value: float | None) -> str:
    return "NA" if value is None else f"{value:.3f}"


def _checkpoint_rows(
    path: Path, *, expected_fingerprint: str | None = None
) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        return {}
    rows: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        value = json.loads(line)
        if "row" in value:
            if value.get("schema_version") != CHECKPOINT_SCHEMA_VERSION:
                continue
            if (
                expected_fingerprint is not None
                and value.get("fingerprint") != expected_fingerprint
            ):
                continue
            row = value["row"]
        elif expected_fingerprint is not None:
            # Legacy checkpoints were keyed only by method/cohort/submission and can silently
            # preserve predictions from a different checkout or source revision.
            continue
        else:
            row = value
        submission_id = str(row["submission_id"])
        previous = rows.get(submission_id)
        if previous is not None and previous != row:
            raise ValueError(f"conflicting duplicate checkpoint row for submission {submission_id}")
        rows[submission_id] = row
    return rows


def _checkpoint_fingerprint(
    *,
    kind: str,
    files: dict[str, str | Path],
    settings: dict[str, Any],
) -> str:
    payload = {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "kind": kind,
        "files": {name: _sha256(path) for name, path in sorted(files.items())},
        "settings": settings,
        "source_tree_sha256": _prediction_source_tree_sha256(),
    }
    return _canonical_sha256(payload)


def _prediction_source_tree_sha256() -> str:
    """Hash prediction code and environment declarations without depending on Git state."""

    root = Path(__file__).resolve().parents[2]
    candidates = sorted(
        path
        for path in (root / "0xreviewer").rglob("*")
        if path.is_file() and path.suffix.lower() in {".py", ".txt", ".json", ".yaml", ".yml"}
    )
    for relative in ("environment.yml", "pyproject.toml"):
        candidate = root / relative
        if candidate.is_file():
            candidates.append(candidate)
    digest = hashlib.sha256()
    for path in sorted(candidates, key=lambda item: item.relative_to(root).as_posix()):
        relative = path.relative_to(root).as_posix().encode("utf-8")
        content = path.read_bytes()
        digest.update(len(relative).to_bytes(4, "big"))
        digest.update(relative)
        digest.update(len(content).to_bytes(8, "big"))
        digest.update(content)
    return digest.hexdigest()


def _write_prediction_rows(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    forbidden = {"gold", "gold_verdict", "label", "human_verdict", "expected"}
    if any(forbidden & set(row) for row in rows):
        raise ValueError("prediction row contains a forbidden label field")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
        newline="\n",
    )


def _load_prediction_rows(path: Path) -> list[ResultRow]:
    if not path.is_file():
        raise ValueError(f"prediction file is missing: {path}")
    rows: list[ResultRow] = []
    for value in _read_jsonl(path):
        clean = {
            key: value
            for key, value in value.items()
            if key not in {"method_id", "runtime_error_type"}
        }
        rows.append(ResultRow.model_validate(clean))
    return rows


def _write_materialization_coverage(
    path: Path, rows: Sequence[RepoMaterialization], out_root: Path
) -> None:
    counts = Counter(row.status for row in rows)
    payload = {
        "schema_version": "final-151-repository-materialization-v1",
        "status_counts": dict(sorted(counts.items())),
        "repositories": [
            {
                "submission_id": row.submission_id,
                "repo_index": row.repo_index,
                "canonical_url": row.canonical_url,
                "status": row.status,
                "error": row.error,
            }
            for row in rows
        ],
    }
    _write_json(path, payload)


def _write_complete_dynamic_summary(
    path: Path,
    records: Sequence[RealLabeledRecord],
    rows: Sequence[dict[str, Any]],
    *,
    artifact_root: Path,
    unavailable: set[str],
) -> None:
    """Write one coverage row per project, including checkpoint-reused reviews."""

    by_submission = {str(row["submission_id"]): row for row in rows}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for record in records:
            row = by_submission[record.id]
            review_path = artifact_root / record.id / "review.json"
            if review_path.is_file():
                review_status = str(json.loads(review_path.read_text(encoding="utf-8"))["status"])
            elif record.id in unavailable:
                review_status = "repository_unavailable"
            else:
                review_status = "checkpoint_reused_without_review"
            stream.write(
                json.dumps(
                    {
                        "submission_id": record.id,
                        "claim_id": row["claim_id"],
                        "review_status": review_status,
                        "verdict": row["verdict"],
                        "rung": row["rung"],
                        "rationale": row["rationale"],
                        "review_artifact": (
                            f"dynamic/{record.id}/review.json" if review_path.is_file() else None
                        ),
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                )
                + "\n"
            )


def _read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_sha256(payload: dict[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    predict = subparsers.add_parser("predict")
    predict.add_argument("--dataset", default=None)
    predict.add_argument("--prediction-manifest", default=None)
    predict.add_argument("--assignments", required=True)
    predict.add_argument("--method-config", required=True)
    predict.add_argument("--repo-pins", required=True)
    predict.add_argument("--repository-availability", required=True)
    predict.add_argument("--out-dir", required=True)
    predict.add_argument("--repo-cache-dir", required=True)
    predict.add_argument("--repo-fallback-cache-dir", default=None)
    predict.add_argument("--checkpoint-root", default=None)
    predict.add_argument(
        "--evidence-query-replay", action="append", dest="evidence_query_replays", default=[]
    )
    predict.add_argument("--method", action="append", dest="methods", default=[])
    predict.add_argument("--workers", type=int, default=8)
    predict.add_argument("--clone-workers", type=int, default=8)
    predict.add_argument("--env-file", default=".env")
    score = subparsers.add_parser("score")
    score.add_argument("--labels-md", required=True)
    score.add_argument(
        "--dataset",
        required=True,
        help="label-free prediction records (.jsonl) or the annotated source list (.md)",
    )
    score.add_argument("--assignments", required=True)
    score.add_argument("--predictions-dir", required=True)
    score.add_argument("--out-dir", required=True)
    score.add_argument("--method", action="append", dest="methods", default=[])
    score.add_argument("--adjudication-receipt", default=None)
    score.add_argument("--ground-truth-audit", default=None)
    dynamic = subparsers.add_parser("dynamic")
    dynamic.add_argument("--dataset", required=True)
    dynamic.add_argument("--assignments", required=True)
    dynamic.add_argument("--repo-pins", required=True)
    dynamic.add_argument("--repository-availability", required=True)
    dynamic.add_argument("--out-dir", required=True)
    dynamic.add_argument("--repo-cache-dir", required=True)
    dynamic.add_argument("--repo-fallback-cache-dir", default=None)
    dynamic.add_argument("--checkpoint-root", default=None)
    dynamic.add_argument("--model", default="deepseek-chat")
    dynamic.add_argument("--base-url", default=None)
    dynamic.add_argument("--budget-seconds", type=int, default=300)
    dynamic.add_argument("--env-file", default=".env")
    dynamic.add_argument("--retry-agent-failures", action="store_true")
    dynamic.add_argument("--workers", type=int, default=1)
    score_dynamic = subparsers.add_parser("score-dynamic")
    score_dynamic.add_argument("--labels-md", required=True)
    score_dynamic.add_argument("--predictions", required=True)
    score_dynamic.add_argument("--out", required=True)
    gate_source = subparsers.add_parser("prepare-dynamic-gate-source")
    gate_source.add_argument("--predictions-dir", required=True)
    gate_source.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    if args.command == "predict":
        load_dotenv(args.env_file)
        result = run_final_predictions(
            dataset_path=args.dataset,
            prediction_manifest_path=args.prediction_manifest,
            assignments_path=args.assignments,
            method_config_path=args.method_config,
            repo_pins_path=args.repo_pins,
            availability_manifest_path=args.repository_availability,
            out_dir=args.out_dir,
            repo_cache_dir=args.repo_cache_dir,
            repo_fallback_cache_dir=args.repo_fallback_cache_dir,
            checkpoint_root=args.checkpoint_root,
            evidence_query_replay_paths=tuple(args.evidence_query_replays),
            methods=tuple(args.methods or METHOD_TO_JUDGE),
            workers=args.workers,
            clone_workers=args.clone_workers,
        )
        print(json.dumps({"status": "completed", "receipt_sha256": result["receipt_sha256"]}))
    elif args.command == "score":
        result = score_single_rater_predictions(
            labels_path=args.labels_md,
            dataset_path=args.dataset,
            assignments_path=args.assignments,
            predictions_dir=args.predictions_dir,
            out_dir=args.out_dir,
            methods=tuple(args.methods or METHOD_TO_JUDGE),
            adjudication_receipt_path=args.adjudication_receipt,
            ground_truth_audit_path=args.ground_truth_audit,
        )
        print(json.dumps({"status": "completed", "result_sha256": result["result_sha256"]}))
    elif args.command == "dynamic":
        load_dotenv(args.env_file)
        result = run_final_dynamic(
            dataset_path=args.dataset,
            assignments_path=args.assignments,
            repo_pins_path=args.repo_pins,
            availability_manifest_path=args.repository_availability,
            out_dir=args.out_dir,
            repo_cache_dir=args.repo_cache_dir,
            repo_fallback_cache_dir=args.repo_fallback_cache_dir,
            checkpoint_root=args.checkpoint_root,
            model=args.model,
            base_url=args.base_url,
            budget_seconds=args.budget_seconds,
            retry_agent_failures=args.retry_agent_failures,
            workers=args.workers,
        )
        print(json.dumps({"status": "completed", "receipt_sha256": result["receipt_sha256"]}))
    elif args.command == "score-dynamic":
        result = score_dynamic_single_rater(
            labels_path=args.labels_md,
            predictions_path=args.predictions,
            out_path=args.out,
        )
        print(json.dumps({"status": "completed", "exact_accuracy": result["exact_accuracy"]}))
    else:
        result = prepare_dynamic_gate_source(
            predictions_dir=args.predictions_dir,
            out_path=args.out,
        )
        print(json.dumps({"status": "completed", **result}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
