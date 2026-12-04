"""Receipt-backed end-to-end cost audit for the external main table.

The paper-facing cost unit is aggregate per-case workflow time over the same 144
cases. This neutralizes differences in worker concurrency. For 0xReviewer, the
measured workflow includes DeepSeek query planning/refinement followed by the
final deterministic v4 prediction. Gold is never opened.
"""

from __future__ import annotations

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from importlib import import_module
import json
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any

from benchmark.common import (
    PROTOCOL_ID,
    canonical_sha256,
    read_json,
    read_jsonl,
    sha256_file,
    sha256_text,
    validate_label_free,
    write_json,
    write_jsonl,
)
from benchmark.run import _method_hash as atomic_method_hash
from benchmark.run import _run_0xreviewer, _verify_prepare


RUN_ID = "external-cem-3bench-end-to-end-cost-v1"
SOURCE_RUN_ID = "external-cem-3bench-v1"
FINAL_RUN_ID = "external-cem-3bench-v4-completeness-gate-posthoc"
FULL_METHOD = "0xreviewer_full_pipeline"
ROW_COUNT = 144
MODEL = "deepseek-v4-flash"
CHECKER_RUN_ID = "external-cem-3bench-v3-packaged-checkers"
PAPER_METHODS = (
    ("dynapyt_callgraph", "dynapyt_callgraph", "DynaPyt", "dynamic trace"),
    ("deepseek_metadata", "deepseek_metadata", "DeepSeek metadata-only", "metadata"),
    ("deepseek_text_only", "deepseek_text_only", "DeepSeek text-only", "pitch + docs"),
    (
        "codevisionary_full_repository",
        "codevisionary_full_repository",
        "CodeVisionary",
        "repo, w/o exec",
    ),
    (
        "cmu_paper_reviewer_cem_adapter",
        "cmu_paper_reviewer_cem_adapter",
        "Paper-reviewer agent",
        "repo, w/o exec",
    ),
    (
        "agent_as_a_judge_full_repository",
        "agent_as_a_judge_full_repository",
        "Agent-as-a-Judge",
        "repo, w/o exec",
    ),
    (
        "deepseek_readonly_agent",
        "deepseek_readonly_agent",
        "DeepSeek read-only agent",
        "repo, read-only",
    ),
    ("scalpel_callgraph", "scalpel_callgraph", "Scalpel", "static call graph"),
    (
        None,
        "official_native_control",
        "Official-Native (oracle-aligned)",
        "native outcome",
    ),
    (FULL_METHOD, "0xreviewer_atomic", "0xReviewer (ours)", "recovered scope"),
)


class CaseTimingBackend:
    """Thread-local, secret-free timing wrapper around an LLM backend."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.id = inner.id
        self._local = threading.local()

    def begin_case(self) -> None:
        self._local.receipts = []

    def complete(self, prompt: str, *, system: str | None = None) -> str:
        started_at = datetime.now(timezone.utc).isoformat()
        started = time.perf_counter()
        try:
            output = self.inner.complete(prompt, system=system)
        except Exception as exc:
            self._receipts().append(
                {
                    "started_at_utc": started_at,
                    "completed_at_utc": datetime.now(timezone.utc).isoformat(),
                    "elapsed_ms": (time.perf_counter() - started) * 1000,
                    "prompt_sha256": sha256_text(prompt),
                    "response_sha256": None,
                    "status": "error",
                    "error_type": type(exc).__name__,
                }
            )
            raise
        self._receipts().append(
            {
                "started_at_utc": started_at,
                "completed_at_utc": datetime.now(timezone.utc).isoformat(),
                "elapsed_ms": (time.perf_counter() - started) * 1000,
                "prompt_sha256": sha256_text(prompt),
                "response_sha256": sha256_text(output),
                "status": "completed",
                "error_type": None,
            }
        )
        return output

    def pop_case(self) -> list[dict[str, Any]]:
        values = list(self._receipts())
        self._local.receipts = []
        return values

    def _receipts(self) -> list[dict[str, Any]]:
        values = getattr(self._local, "receipts", None)
        if values is None:
            values = []
            self._local.receipts = values
        return values


def run_full_0x(
    bench: Path,
    out_dir: Path,
    *,
    workers: int = 4,
) -> dict[str, Any]:
    EvidenceQueryPlanner = import_module("0xreviewer.claims.evidence_query").EvidenceQueryPlanner
    OpenAIBackend = import_module("0xreviewer.harness.backends").OpenAIBackend
    _schema = import_module("0xreviewer.schema")
    Claim = _schema.Claim
    Submission = _schema.Submission

    run_started = time.perf_counter()
    bench = bench.resolve()
    repo = bench.parent
    out_dir = out_dir.resolve()
    source = bench / "results" / SOURCE_RUN_ID
    final = bench / "results" / FINAL_RUN_ID
    inputs_path = bench / "work" / "private_inputs.jsonl"
    prepare = read_json(source / "prepare_receipt.json")
    _verify_prepare(bench, inputs_path, prepare)
    inputs = read_jsonl(inputs_path)
    if len(inputs) != ROW_COUNT:
        raise ValueError("end-to-end cost run requires the frozen 144-case cohort")
    for row in inputs:
        validate_label_free(row)

    formal_rows = {
        row["case_id"]: row
        for row in read_jsonl(final / "predictions" / "0xreviewer_atomic.jsonl")
    }
    if len(formal_rows) != ROW_COUNT:
        raise ValueError("sealed final-v4 predictions do not contain 144 cases")
    formal_receipt = _verified_self_hash(
        final / "prediction_receipt.json", "receipt_sha256"
    )
    current_atomic_hash = atomic_method_hash(bench, "0xreviewer_atomic")
    if current_atomic_hash != formal_receipt["method_hash"]:
        raise ValueError("current deterministic method differs from sealed final v4")

    full_method_hash = _full_method_hash(repo, bench)
    fingerprint = canonical_sha256(
        {
            "schema_version": "0xreviewer-full-cost-fingerprint-v1",
            "protocol_id": PROTOCOL_ID,
            "input_sha256": prepare["private_inputs_sha256"],
            "formal_prediction_receipt_sha256": formal_receipt["receipt_sha256"],
            "atomic_method_hash": current_atomic_hash,
            "full_method_hash": full_method_hash,
            "requested_model": MODEL,
            "temperature": 0.0,
            "thinking": "disabled",
        }
    )
    checkpoint = bench / "work" / "checkpoints-end-to-end-cost-v1" / f"{FULL_METHOD}.jsonl"
    completed, checkpoint_receipts = _load_checkpoint(checkpoint, fingerprint)
    checkpoint_rows_reused = len(completed)
    todo = [row for row in inputs if row["case_id"] not in completed]

    backend = CaseTimingBackend(
        OpenAIBackend(
            MODEL,
            base_url="https://api.deepseek.com",
            temperature=0.0,
            timeout_s=30.0,
            max_retries=0,
            thinking="disabled",
        )
    )
    planner = EvidenceQueryPlanner(backend)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    provider_by_case = dict(checkpoint_receipts)

    def execute(value: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        started = time.perf_counter()
        claim = Claim.model_validate(value["claim"])
        submission = Submission.model_validate(value["submission"])
        backend.begin_case()
        planner_error_type: str | None = None
        planner_receipt: Any = None
        try:
            planner_receipt = planner.plan(submission, claim)
        except Exception as exc:
            planner_error_type = type(exc).__name__
        provider_receipts = backend.pop_case()
        deterministic = _run_0xreviewer(value, current_atomic_hash)
        row = {
            **deterministic,
            "method_id": FULL_METHOD,
            "method_hash": full_method_hash,
            "backbone_id": f"{deterministic['backbone_id']}+planner:{backend.id}",
            "runtime_ms": round((time.perf_counter() - started) * 1000, 3),
            "deterministic_runtime_ms": deterministic["runtime_ms"],
            "api_runtime_ms": round(
                sum(float(item["elapsed_ms"]) for item in provider_receipts),
                3,
            ),
            "call_count_observed": len(provider_receipts),
            "planner_atom_count": (
                len(planner_receipt.atoms) if planner_receipt is not None else 0
            ),
            "planner_error_type": planner_error_type,
            "planner_prompt_sha256": (
                planner_receipt.prompt_sha256 if planner_receipt is not None else None
            ),
            "planner_response_sha256": (
                planner_receipt.response_sha256 if planner_receipt is not None else None
            ),
            "refinement_prompt_sha256": (
                planner_receipt.refinement_prompt_sha256
                if planner_receipt is not None
                else None
            ),
            "refinement_response_sha256": (
                planner_receipt.refinement_response_sha256
                if planner_receipt is not None
                else None
            ),
        }
        return row, provider_receipts

    if todo:
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futures = {pool.submit(execute, row): row for row in todo}
            done_count = 0
            for future in as_completed(futures):
                source_row = futures[future]
                prediction, provider_receipts = future.result()
                case = source_row["case_id"]
                wrapper = {
                    "schema_version": "0xreviewer-full-cost-checkpoint-v1",
                    "fingerprint": fingerprint,
                    "row": prediction,
                    "provider_receipts": provider_receipts,
                }
                with lock:
                    with checkpoint.open("a", encoding="utf-8", newline="\n") as stream:
                        stream.write(
                            json.dumps(wrapper, ensure_ascii=False, sort_keys=True) + "\n"
                        )
                        stream.flush()
                    completed[case] = prediction
                    provider_by_case[case] = provider_receipts
                    done_count += 1
                    if done_count % 12 == 0 or done_count == len(todo):
                        print(f"{FULL_METHOD}: {done_count}/{len(todo)} fresh cases", flush=True)

    expected = {row["case_id"] for row in inputs}
    if set(completed) != expected or set(provider_by_case) != expected:
        raise ValueError("full 0xReviewer checkpoint does not cover all 144 cases")
    rows = [completed[case] for case in sorted(expected)]
    mismatch_cases = [
        row["case_id"]
        for row in rows
        if _decision_projection(row) != _decision_projection(formal_rows[row["case_id"]])
    ]
    if mismatch_cases:
        raise ValueError(
            "API-inclusive pipeline changed sealed v4 decisions: "
            f"{mismatch_cases[:5]} ({len(mismatch_cases)} total)"
        )

    prediction_dir = out_dir / "predictions"
    receipt_dir = out_dir / "receipts"
    predictions_path = prediction_dir / f"{FULL_METHOD}.jsonl"
    write_jsonl(predictions_path, rows)
    provider_rows: list[dict[str, Any]] = []
    for case in sorted(provider_by_case):
        for call_index, item in enumerate(provider_by_case[case]):
            provider_rows.append(
                {
                    "schema_version": "0xreviewer-full-cost-provider-receipt-v1",
                    "case_id": case,
                    "call_index": call_index,
                    "requested_model": MODEL,
                    "temperature": 0.0,
                    "thinking": "disabled",
                    **item,
                }
            )
    provider_path = receipt_dir / f"{FULL_METHOD}.provider.jsonl"
    write_jsonl(provider_path, provider_rows)
    batch_wall_seconds = time.perf_counter() - run_started
    manifest: dict[str, Any] = {
        "schema_version": "0xreviewer-full-cost-manifest-v1",
        "run_id": RUN_ID,
        "method": FULL_METHOD,
        "protocol_id": PROTOCOL_ID,
        "row_count": len(rows),
        "workers": workers,
        "requested_model": MODEL,
        "temperature": 0.0,
        "thinking": "disabled",
        "input_sha256": prepare["private_inputs_sha256"],
        "formal_prediction_receipt_sha256": formal_receipt["receipt_sha256"],
        "atomic_method_hash": current_atomic_hash,
        "full_method_hash": full_method_hash,
        "fingerprint": fingerprint,
        "predictions_sha256": sha256_file(predictions_path),
        "provider_receipts_sha256": sha256_file(provider_path),
        "provider_call_count": len(provider_rows),
        "provider_error_count": sum(
            item["status"] != "completed" for item in provider_rows
        ),
        "planner_error_case_count": sum(
            row["planner_error_type"] is not None for row in rows
        ),
        "decision_mismatch_count_vs_sealed_v4": 0,
        "aggregate_end_to_end_seconds": sum(
            float(row["runtime_ms"]) for row in rows
        )
        / 1000,
        "aggregate_api_seconds": sum(
            float(row["api_runtime_ms"]) for row in rows
        )
        / 1000,
        "aggregate_deterministic_seconds": sum(
            float(row["deterministic_runtime_ms"]) for row in rows
        )
        / 1000,
        "observed_parallel_batch_wall_seconds": batch_wall_seconds,
        "checkpoint_rows_reused": checkpoint_rows_reused,
        "fresh_case_count": len(todo),
        "gold_loaded_during_prediction": False,
        "existing_formal_predictions_used_for_verdicts": False,
        "formal_predictions_used_only_for_post_prediction_decision_equivalence": True,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    manifest["manifest_sha256"] = canonical_sha256(manifest)
    write_json(out_dir / "0xreviewer_full_pipeline.manifest.json", manifest)
    return manifest


def run_checkers(
    bench: Path,
    out_dir: Path,
    *,
    scalpel_python: Path,
    dynapyt_python: Path,
    timeout: float = 20.0,
) -> dict[str, Any]:
    """Retime the two packaged checkers from case dispatch through prediction."""
    from benchmark.checker_run import _dynapyt, _scalpel

    bench = bench.resolve()
    out_dir = out_dir.resolve()
    inputs_path = bench / "work" / "private_inputs.jsonl"
    inputs = read_jsonl(inputs_path)
    if len(inputs) != ROW_COUNT:
        raise ValueError("checker cost run requires the frozen 144-case cohort")
    for row in inputs:
        validate_label_free(row)

    formal_root = bench / "results" / CHECKER_RUN_ID / "predictions"
    prediction_root = out_dir / "predictions"
    prediction_root.mkdir(parents=True, exist_ok=True)
    drivers = {
        "scalpel_callgraph": bench / "tools" / "scalpel_driver.py",
        "dynapyt_callgraph": bench / "tools" / "dynapyt_driver.py",
    }
    interpreters = {
        "scalpel_callgraph": scalpel_python.resolve(),
        "dynapyt_callgraph": dynapyt_python.resolve(),
    }
    functions = {
        "scalpel_callgraph": _scalpel,
        "dynapyt_callgraph": _dynapyt,
    }
    methods: dict[str, dict[str, Any]] = {}
    for method in ("scalpel_callgraph", "dynapyt_callgraph"):
        formal = {
            row["case_id"]: row
            for row in read_jsonl(formal_root / f"{method}.jsonl")
        }
        started_batch = time.perf_counter()
        rows: list[dict[str, Any]] = []
        for index, case in enumerate(inputs, start=1):
            started = time.perf_counter()
            row = functions[method](
                case,
                Path(case["repo_path"]),
                python=interpreters[method],
                driver=drivers[method],
                timeout=timeout,
            )
            row["cost_runtime_ms"] = round(
                (time.perf_counter() - started) * 1000,
                3,
            )
            rows.append(row)
            if index % 12 == 0:
                print(f"{method}: {index}/{ROW_COUNT} fresh cases", flush=True)
        mismatches = [
            row["case_id"]
            for row in rows
            if _checker_projection(row)
            != _checker_projection(formal[row["case_id"]])
        ]
        if mismatches:
            raise ValueError(
                f"fresh {method} changed formal decisions: "
                f"{mismatches[:5]} ({len(mismatches)} total)"
            )
        path = prediction_root / f"{method}.cost.jsonl"
        write_jsonl(path, rows)
        methods[method] = {
            "row_count": len(rows),
            "aggregate_end_to_end_seconds": sum(
                float(row["cost_runtime_ms"]) for row in rows
            )
            / 1000,
            "observed_sequential_batch_wall_seconds": (
                time.perf_counter() - started_batch
            ),
            "decision_mismatch_count_vs_formal": 0,
            "runtime_error_count": sum(
                row["receipt"].get("returncode") not in {None, 0}
                for row in rows
            ),
            "predictions_sha256": sha256_file(path),
            "formal_predictions_sha256": sha256_file(
                formal_root / f"{method}.jsonl"
            ),
            "interpreter": str(interpreters[method]),
            "driver_sha256": sha256_file(drivers[method]),
        }

    manifest: dict[str, Any] = {
        "schema_version": "0xreviewer-checker-cost-manifest-v1",
        "run_id": RUN_ID,
        "input_sha256": sha256_file(inputs_path),
        "methods": methods,
        "gold_loaded_during_prediction": False,
        "existing_formal_predictions_used_for_verdicts": False,
        "formal_predictions_used_only_for_post_prediction_decision_equivalence": True,
        "timing_boundary": (
            "per-case dispatch through full checker subprocess, output parsing, "
            "and prediction-row construction"
        ),
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    manifest["manifest_sha256"] = canonical_sha256(manifest)
    write_json(out_dir / "checker_cost.manifest.json", manifest)
    return manifest


def build_cost_audit(bench: Path, out_dir: Path) -> dict[str, Any]:
    bench = bench.resolve()
    out_dir = out_dir.resolve()
    full_manifest = _verified_self_hash(
        out_dir / "0xreviewer_full_pipeline.manifest.json",
        "manifest_sha256",
    )
    checker_manifest = _verified_self_hash(
        out_dir / "checker_cost.manifest.json",
        "manifest_sha256",
    )
    sources = _cost_sources(bench, out_dir)
    rows: list[dict[str, Any]] = []
    for source in sources:
        predictions = read_jsonl(source["predictions"])
        if len(predictions) != ROW_COUNT:
            raise ValueError(f"{source['method']} does not contain 144 prediction rows")
        total = source["extract_total"](predictions)
        provider_path = source.get("provider")
        provider_rows = read_jsonl(provider_path) if provider_path else []
        rows.append(
            {
                "method": source["method"],
                "display_name": source["display_name"],
                "n": ROW_COUNT,
                "aggregate_end_to_end_seconds": total,
                "mean_seconds_per_case": total / ROW_COUNT,
                "api_call_count": len(provider_rows),
                "runtime_error_count": source["error_count"](predictions),
                "timing_source": source["timing_source"],
                "predictions_sha256": sha256_file(source["predictions"]),
                "provider_receipts_sha256": (
                    sha256_file(provider_path) if provider_path else None
                ),
                "provider_batch_span_seconds": (
                    _provider_span(provider_rows) if provider_rows else None
                ),
            }
        )
    full_row = next(row for row in rows if row["method"] == FULL_METHOD)
    if abs(
        full_row["aggregate_end_to_end_seconds"]
        - full_manifest["aggregate_end_to_end_seconds"]
    ) > 1e-6:
        raise ValueError("full 0xReviewer cost differs from its manifest")

    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "COMPARISON.csv"
    markdown_path = out_dir / "COMPARISON.md"
    _write_cost_csv(csv_path, rows)
    _write_cost_markdown(markdown_path, rows)
    paper_csv_path = out_dir / "PAPER_TABLE.csv"
    paper_markdown_path = out_dir / "PAPER_TABLE.md"
    paper_rows = _build_paper_rows(bench, rows)
    _write_paper_csv(paper_csv_path, paper_rows)
    _write_paper_markdown(paper_markdown_path, paper_rows)
    manifest: dict[str, Any] = {
        "schema_version": "0xreviewer-main-table-cost-audit-v1",
        "run_id": RUN_ID,
        "unit": "aggregate end-to-end per-case workflow seconds over 144 cases",
        "concurrency_policy": (
            "sum per-case workflow timers so worker-count differences do not change Cost"
        ),
        "row_count": len(rows),
        "methods": rows,
        "full_0x_manifest_sha256": full_manifest["manifest_sha256"],
        "checker_cost_manifest_sha256": checker_manifest["manifest_sha256"],
        "comparison_csv_sha256": sha256_file(csv_path),
        "comparison_markdown_sha256": sha256_file(markdown_path),
        "paper_table_csv_sha256": sha256_file(paper_csv_path),
        "paper_table_markdown_sha256": sha256_file(paper_markdown_path),
        "timing_boundary": (
            "frozen per-case input available through prediction-row construction; "
            "excludes one-time environment installation, benchmark construction, "
            "gold loading, and scoring"
        ),
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    manifest["manifest_sha256"] = canonical_sha256(manifest)
    write_json(out_dir / "manifest.json", manifest)
    return manifest


def _cost_sources(bench: Path, out_dir: Path) -> list[dict[str, Any]]:
    results = bench / "results"

    def runtime_sum(rows: list[dict[str, Any]]) -> float:
        return sum(float(row["runtime_ms"]) for row in rows) / 1000

    def checker_sum(rows: list[dict[str, Any]]) -> float:
        return sum(float(row["cost_runtime_ms"]) for row in rows) / 1000

    def runtime_errors(rows: list[dict[str, Any]]) -> int:
        return sum(row.get("runtime_error_type") is not None for row in rows)

    def checker_errors(rows: list[dict[str, Any]]) -> int:
        return sum(
            row["receipt"].get("returncode") not in {None, 0} for row in rows
        )
    return [
        {
            "method": "dynapyt_callgraph",
            "display_name": "DynaPyt",
            "predictions": results
            / "efficiency"
            / RUN_ID
            / "predictions"
            / "dynapyt_callgraph.cost.jsonl",
            "provider": None,
            "extract_total": checker_sum,
            "error_count": checker_errors,
            "timing_source": "fresh sum prediction cost_runtime_ms",
        },
        {
            "method": "deepseek_metadata",
            "display_name": "DeepSeek metadata-only",
            "predictions": results
            / SOURCE_RUN_ID
            / "predictions"
            / "deepseek_metadata.jsonl",
            "provider": results
            / SOURCE_RUN_ID
            / "receipts"
            / "deepseek_metadata.provider.jsonl",
            "extract_total": runtime_sum,
            "error_count": runtime_errors,
            "timing_source": "sum prediction runtime_ms",
        },
        {
            "method": "deepseek_text_only",
            "display_name": "DeepSeek text-only",
            "predictions": results
            / SOURCE_RUN_ID
            / "predictions"
            / "deepseek_text_only.jsonl",
            "provider": results
            / SOURCE_RUN_ID
            / "receipts"
            / "deepseek_text_only.provider.jsonl",
            "extract_total": runtime_sum,
            "error_count": runtime_errors,
            "timing_source": "sum prediction runtime_ms",
        },
        {
            "method": "codevisionary_full_repository",
            "display_name": "CodeVisionary",
            "predictions": results
            / "external-cem-3bench-v2-six-methods"
            / "predictions"
            / "codevisionary_full_repository.jsonl",
            "provider": results
            / "external-cem-3bench-v2-six-methods"
            / "receipts"
            / "codevisionary_full_repository.provider.jsonl",
            "extract_total": runtime_sum,
            "error_count": runtime_errors,
            "timing_source": "sum prediction runtime_ms",
        },
        {
            "method": "cmu_paper_reviewer_cem_adapter",
            "display_name": "Paper-reviewer agent",
            "predictions": results
            / "external-cem-3bench-v5-cmu-paper-reviewer-adapter"
            / "predictions"
            / "cmu_paper_reviewer_cem_adapter.jsonl",
            "provider": results
            / "external-cem-3bench-v5-cmu-paper-reviewer-adapter"
            / "receipts"
            / "cmu_paper_reviewer_cem_adapter.provider.jsonl",
            "extract_total": runtime_sum,
            "error_count": runtime_errors,
            "timing_source": "sum prediction runtime_ms",
        },
        {
            "method": "agent_as_a_judge_full_repository",
            "display_name": "Agent-as-a-Judge",
            "predictions": results
            / "external-cem-3bench-v2-six-methods"
            / "predictions"
            / "agent_as_a_judge_full_repository.jsonl",
            "provider": results
            / "external-cem-3bench-v2-six-methods"
            / "receipts"
            / "agent_as_a_judge_full_repository.provider.jsonl",
            "extract_total": runtime_sum,
            "error_count": runtime_errors,
            "timing_source": "sum prediction runtime_ms",
        },
        {
            "method": "deepseek_readonly_agent",
            "display_name": "DeepSeek read-only agent",
            "predictions": results
            / SOURCE_RUN_ID
            / "predictions"
            / "deepseek_readonly_agent.jsonl",
            "provider": results
            / SOURCE_RUN_ID
            / "receipts"
            / "deepseek_readonly_agent.provider.jsonl",
            "extract_total": runtime_sum,
            "error_count": runtime_errors,
            "timing_source": "sum prediction runtime_ms",
        },
        {
            "method": "scalpel_callgraph",
            "display_name": "Scalpel",
            "predictions": results
            / "efficiency"
            / RUN_ID
            / "predictions"
            / "scalpel_callgraph.cost.jsonl",
            "provider": None,
            "extract_total": checker_sum,
            "error_count": checker_errors,
            "timing_source": "fresh sum prediction cost_runtime_ms",
        },
        {
            "method": FULL_METHOD,
            "display_name": "0xReviewer (full pipeline)",
            "predictions": out_dir / "predictions" / f"{FULL_METHOD}.jsonl",
            "provider": out_dir / "receipts" / f"{FULL_METHOD}.provider.jsonl",
            "extract_total": runtime_sum,
            "error_count": lambda rows: sum(
                row.get("planner_error_type") is not None
                or row.get("runtime_error_type") is not None
                for row in rows
            ),
            "timing_source": "fresh sum prediction runtime_ms",
        },
    ]


def _decision_projection(row: dict[str, Any]) -> tuple[Any, ...]:
    return tuple(
        row.get(field)
        for field in (
            "case_id",
            "verdict",
            "rung",
            "evidence_level",
            "evidence_pointer",
            "reason_code",
        )
    )


def _checker_projection(row: dict[str, Any]) -> tuple[Any, ...]:
    return tuple(
        row.get(field)
        for field in (
            "case_id",
            "benchmark",
            "cluster_id",
            "input_sha256",
            "method",
            "verdict",
            "reason",
        )
    )


def _full_method_hash(repo: Path, bench: Path) -> str:
    paths = (
        Path(__file__),
        bench / "run.py",
        bench / "common.py",
        bench / "protocol.json",
        repo / "0xreviewer" / "claims" / "evidence_query.py",
        repo / "0xreviewer" / "claims" / "repository_query.py",
        repo / "0xreviewer" / "claims" / "prompts" / "evidence_query.txt",
        repo / "0xreviewer" / "claims" / "prompts" / "evidence_query_refine.txt",
        repo / "0xreviewer" / "eg" / "repository_survey.py",
        repo / "0xreviewer" / "eg" / "evidence_completeness.py",
    )
    return canonical_sha256(
        [(path.relative_to(repo).as_posix(), sha256_file(path)) for path in paths]
    )


def _load_checkpoint(
    path: Path,
    fingerprint: str,
) -> tuple[dict[str, dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    completed: dict[str, dict[str, Any]] = {}
    receipts: dict[str, list[dict[str, Any]]] = {}
    if not path.is_file():
        return completed, receipts
    for wrapper in read_jsonl(path):
        if wrapper.get("fingerprint") != fingerprint:
            continue
        row = wrapper["row"]
        case = str(row["case_id"])
        completed[case] = row
        receipts[case] = list(wrapper["provider_receipts"])
    return completed, receipts


def _provider_span(rows: list[dict[str, Any]]) -> float:
    starts = [
        datetime.fromisoformat(str(row["started_at_utc"]))
        for row in rows
        if row.get("started_at_utc")
    ]
    ends = [
        datetime.fromisoformat(str(row["completed_at_utc"]))
        for row in rows
        if row.get("completed_at_utc")
    ]
    return (max(ends) - min(starts)).total_seconds() if starts and ends else 0.0


def _write_cost_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    header = (
        "method,display_name,n,aggregate_end_to_end_seconds,mean_seconds_per_case,"
        "api_call_count,runtime_error_count,provider_batch_span_seconds,timing_source\n"
    )
    body = "".join(
        (
            f"{row['method']},{row['display_name']},{row['n']},"
            f"{row['aggregate_end_to_end_seconds']:.6f},"
            f"{row['mean_seconds_per_case']:.6f},{row['api_call_count']},"
            f"{row['runtime_error_count']},"
            f"{'' if row['provider_batch_span_seconds'] is None else format(row['provider_batch_span_seconds'], '.6f')},"
            f"{row['timing_source']}\n"
        )
        for row in rows
    )
    path.write_text(header + body, encoding="utf-8", newline="\n")


def _write_cost_markdown(path: Path, rows: list[dict[str, Any]]) -> None:
    lines = [
        "# External main-table end-to-end cost audit",
        "",
        "Cost is aggregate per-case workflow time over the same 144 cases. Per-case "
        "times are summed so different worker counts do not change the paper value. "
        "The 0xReviewer row includes fresh DeepSeek query planning/refinement and final "
        "deterministic v4 prediction; its decisions are identical to the sealed v4 row.",
        "",
        "| Method | Cases | API calls | Total cost (s) | Mean/case (s) | Errors |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['display_name']} | {row['n']} | {row['api_call_count']} | "
            f"{row['aggregate_end_to_end_seconds']:.1f} | "
            f"{row['mean_seconds_per_case']:.3f} | {row['runtime_error_count']} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def _build_paper_rows(
    bench: Path,
    cost_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    metrics_path = bench / "results" / "COMPARISON.csv"
    with metrics_path.open(encoding="utf-8", newline="") as stream:
        metrics = {
            row["method"]: row
            for row in csv.DictReader(stream)
            if row["dataset"] == "external_3bench" and row["slice"] == "all"
        }
    costs = {row["method"]: row for row in cost_rows}
    rows: list[dict[str, Any]] = []
    for cost_method, metric_method, display_name, source_access in PAPER_METHODS:
        metric = metrics[metric_method]
        cost = costs.get(cost_method) if cost_method is not None else None
        rows.append(
            {
                "method": display_name,
                "source_access": source_access,
                "exact_accuracy": float(metric["exact_accuracy"]),
                "exact_cluster_bootstrap95_low": float(
                    metric["exact_cluster_bootstrap95_low"]
                ),
                "exact_cluster_bootstrap95_high": float(
                    metric["exact_cluster_bootstrap95_high"]
                ),
                "macro_f1": float(metric["macro_f1"]),
                "cem_f1": float(metric["cem_f1"]),
                "false_cem_rate": float(metric["false_cem_rate"]),
                "coverage": float(metric["coverage"]),
                "cost_seconds": (
                    float(cost["aggregate_end_to_end_seconds"])
                    if cost is not None
                    else None
                ),
            }
        )
    return rows


def _write_paper_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = (
        "method",
        "source_access",
        "exact_accuracy",
        "exact_cluster_bootstrap95_low",
        "exact_cluster_bootstrap95_high",
        "macro_f1",
        "cem_f1",
        "false_cem_rate",
        "coverage",
        "cost_seconds",
    )
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _write_paper_markdown(path: Path, rows: list[dict[str, Any]]) -> None:
    lines = [
        "# External main result with audited end-to-end cost",
        "",
        "Cost (s) is the sum of per-case end-to-end inference workflow latency over "
        "the same 144 frozen inputs. It includes all method/API calls and prediction "
        "construction, and excludes one-time environment installation, benchmark "
        "construction, gold loading, and scoring. Official-Native is an oracle-aligned "
        "control rather than an independently executed method, so its cost is not reported.",
        "",
        "| Method | Source access | Exact (95% CI) | Macro-F1 | CEM-F1 | False-CEM | Coverage | Cost (s) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        exact = (
            f"{row['exact_accuracy']:.3f} "
            f"({row['exact_cluster_bootstrap95_low']:.3f}-"
            f"{row['exact_cluster_bootstrap95_high']:.3f})"
        )
        cost = "N/A" if row["cost_seconds"] is None else f"{row['cost_seconds']:.1f}"
        lines.append(
            f"| {row['method']} | {row['source_access']} | {exact} | "
            f"{row['macro_f1']:.3f} | {row['cem_f1']:.3f} | "
            f"{row['false_cem_rate']:.3f} | {row['coverage']:.3f} | {cost} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def _verified_self_hash(path: Path, field: str) -> dict[str, Any]:
    value = read_json(path)
    expected = value.pop(field)
    try:
        if canonical_sha256(value) != expected:
            raise ValueError(f"self-hash mismatch: {path}")
    finally:
        value[field] = expected
    return value


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run-0x")
    run.add_argument("--root", default="benchmark")
    run.add_argument(
        "--out-dir",
        default=f"benchmark/results/efficiency/{RUN_ID}",
    )
    run.add_argument("--workers", type=int, default=4)
    checkers = commands.add_parser("run-checkers")
    checkers.add_argument("--root", default="benchmark")
    checkers.add_argument(
        "--out-dir",
        default=f"benchmark/results/efficiency/{RUN_ID}",
    )
    checkers.add_argument(
        "--scalpel-python",
        default=os.getenv("SCALPEL_PYTHON"),
    )
    checkers.add_argument(
        "--dynapyt-python",
        default=os.getenv("DYNAPYT_PYTHON", sys.executable),
    )
    checkers.add_argument("--timeout", type=float, default=20.0)
    audit = commands.add_parser("audit")
    audit.add_argument("--root", default="benchmark")
    audit.add_argument(
        "--out-dir",
        default=f"benchmark/results/efficiency/{RUN_ID}",
    )
    return parser


def main() -> None:
    load_dotenv = import_module("0xreviewer.harness.env").load_dotenv

    parser = _parser()
    args = parser.parse_args()
    bench = Path(args.root).resolve()
    out_dir = Path(args.out_dir).resolve()
    if args.command == "run-0x":
        load_dotenv(bench.parent / ".env")
        result = run_full_0x(bench, out_dir, workers=args.workers)
    elif args.command == "run-checkers":
        if not args.scalpel_python:
            parser.error("--scalpel-python or SCALPEL_PYTHON is required")
        result = run_checkers(
            bench,
            out_dir,
            scalpel_python=Path(args.scalpel_python),
            dynapyt_python=Path(args.dynapyt_python),
            timeout=args.timeout,
        )
    else:
        result = build_cost_audit(bench, out_dir)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
