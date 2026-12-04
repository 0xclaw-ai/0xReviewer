"""Run the label-free CMU Paper Reviewer-style CEM adapter externally.

The method is an explicitly post-hoc task adaptation.  This prediction command
does not accept a gold-label path.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from importlib import import_module
import json
from pathlib import Path
import threading
import time
from typing import Any

from benchmark.common import (
    PROTOCOL_ID,
    canonical_sha256,
    read_json,
    read_jsonl,
    sha256_file,
    validate_label_free,
    write_json,
    write_jsonl,
)
from benchmark.external_run import MultiRecordingBackend
from benchmark.run import _load_checkpoint, _save_provider_receipts, _verify_prepare
_cmu_paper_reviewer = import_module("0xreviewer.baselines.cmu_paper_reviewer")
_schema = import_module("0xreviewer.schema")

CMUPaperReviewerCEMAdapter = _cmu_paper_reviewer.CMUPaperReviewerCEMAdapter
OpenAIBackend = import_module("0xreviewer.harness.backends").OpenAIBackend
load_dotenv = import_module("0xreviewer.harness.env").load_dotenv
Claim = _schema.Claim
Submission = _schema.Submission


RUN_ID = "external-cem-3bench-v5-cmu-paper-reviewer-adapter"
METHOD = "cmu_paper_reviewer_cem_adapter"
EXPECTED_CALLS = 2


def run_reviewer(root: str | Path, *, workers: int = 4) -> dict[str, Any]:
    bench = Path(root).resolve()
    repo = bench.parent
    protocol_path = bench / "reviewer_baseline_protocol.json"
    protocol = read_json(protocol_path)
    if (
        protocol["method_id"] != METHOD
        or protocol["prediction_policy"]["gold_loaded_during_prediction"] is not False
        or protocol["inference_status"] != "exploratory post-hoc task adaptation"
    ):
        raise ValueError("reviewer baseline protocol policy mismatch")

    parent = bench / "results" / "external-cem-3bench-v1"
    inputs_path = bench / "work" / "private_inputs.jsonl"
    prepare = read_json(parent / "prepare_receipt.json")
    _verify_prepare(bench, inputs_path, prepare)
    inputs = read_jsonl(inputs_path)
    if len(inputs) != 144:
        raise ValueError("reviewer baseline requires the complete 144-case cohort")
    for row in inputs:
        validate_label_free(row)

    source_files = (
        Path(__file__),
        repo / "0xreviewer" / "baselines" / "cmu_paper_reviewer.py",
        repo / "0xreviewer" / "baselines" / "prompts" / "cmu_reviewer_cem_review.txt",
        repo / "0xreviewer" / "baselines" / "prompts" / "cmu_reviewer_cem_decide.txt",
        protocol_path,
    )
    method_hash = canonical_sha256(
        [
            (path.relative_to(repo).as_posix(), sha256_file(path))
            for path in source_files
        ]
    )
    fingerprint = canonical_sha256(
        {
            "schema_version": "cmu-reviewer-cem-fingerprint-v1",
            "protocol_sha256": sha256_file(protocol_path),
            "method_hash": method_hash,
            "private_inputs_sha256": prepare["private_inputs_sha256"],
            "requested_model": "deepseek-v4-flash",
        }
    )

    load_dotenv(repo / ".env")
    backend = MultiRecordingBackend(
        OpenAIBackend(
            "deepseek-v4-flash",
            base_url="https://api.deepseek.com",
            temperature=0.0,
            timeout_s=30.0,
            max_retries=0,
            thinking="disabled",
        )
    )
    judge = CMUPaperReviewerCEMAdapter(backend)
    results = bench / "results" / RUN_ID
    checkpoint = bench / "work" / "checkpoints-reviewer-v1" / f"{METHOD}.jsonl"
    completed = _load_checkpoint(checkpoint, fingerprint)
    todo = [row for row in inputs if row["case_id"] not in completed]
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()

    def execute(value: dict[str, Any]) -> dict[str, Any]:
        return _run_case(value, judge, backend, method_hash)

    if todo:
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futures = {pool.submit(execute, row): row for row in todo}
            for future in as_completed(futures):
                source = futures[future]
                try:
                    prediction = future.result()
                except Exception as exc:
                    prediction = _error_row(source, method_hash, type(exc).__name__)
                wrapper = {
                    "schema_version": "0xreviewer-external-checkpoint-v1",
                    "fingerprint": fingerprint,
                    "row": prediction,
                }
                with lock:
                    with checkpoint.open("a", encoding="utf-8", newline="\n") as stream:
                        stream.write(
                            json.dumps(wrapper, ensure_ascii=False, sort_keys=True)
                            + "\n"
                        )
                        stream.flush()
                    completed[source["case_id"]] = prediction

    expected_ids = {row["case_id"] for row in inputs}
    if set(completed) != expected_ids:
        raise ValueError("reviewer checkpoint does not cover the complete cohort")
    rows = [
        completed[row["case_id"]]
        for row in sorted(inputs, key=lambda item: item["case_id"])
    ]
    predictions_path = results / "predictions" / f"{METHOD}.jsonl"
    write_jsonl(predictions_path, rows)
    provider_path, provider_summary = _save_provider_receipts(
        results,
        METHOD,
        fingerprint,
        backend.inner.request_receipts,
    )
    receipt = {
        "schema_version": "cmu-paper-reviewer-cem-receipt-v1",
        "protocol_id": protocol["protocol_id"],
        "source_protocol_id": PROTOCOL_ID,
        "run_id": RUN_ID,
        "method": METHOD,
        "judge_id": judge.id,
        "backbone_id": backend.id,
        "requested_model": "deepseek-v4-flash",
        "method_hash": method_hash,
        "fingerprint": fingerprint,
        "input_sha256": prepare["private_inputs_sha256"],
        "predictions_sha256": sha256_file(predictions_path),
        "provider_receipts_sha256": sha256_file(provider_path),
        "row_count": len(rows),
        "calls_per_case_expected": EXPECTED_CALLS,
        "workflow_calls_observed": sum(row["call_count_observed"] for row in rows),
        "complete_workflow_count": sum(
            row["call_count_observed"] == EXPECTED_CALLS
            and row["runtime_error_type"] is None
            for row in rows
        ),
        "runtime_error_count": sum(
            row["runtime_error_type"] is not None for row in rows
        ),
        "gold_loaded_during_prediction": False,
        "adaptation_disclosed": True,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        **provider_summary,
    }
    receipt["receipt_sha256"] = canonical_sha256(receipt)
    write_json(results / "receipts" / f"{METHOD}.json", receipt)

    seal = {
        "schema_version": "cmu-paper-reviewer-cem-prediction-seal-v1",
        "protocol_id": protocol["protocol_id"],
        "run_id": RUN_ID,
        "method": METHOD,
        "input_sha256": prepare["private_inputs_sha256"],
        "predictions_sha256": receipt["predictions_sha256"],
        "provider_receipts_sha256": receipt["provider_receipts_sha256"],
        "receipt_sha256": receipt["receipt_sha256"],
        "row_count": len(rows),
        "gold_loaded_during_prediction": False,
        "post_hoc_adaptation_disclosed": True,
        "sealed_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    seal["seal_sha256"] = canonical_sha256(seal)
    write_json(results / "prediction_seal.json", seal)
    return receipt


def _run_case(
    value: dict[str, Any],
    judge: CMUPaperReviewerCEMAdapter,
    backend: MultiRecordingBackend,
    method_hash: str,
) -> dict[str, Any]:
    started = time.perf_counter()
    claim = Claim.model_validate(value["claim"])
    submission = Submission.model_validate(value["submission"])
    backend.begin_case()
    result = None
    error: Exception | None = None
    try:
        result = judge.judge(submission, claim)
    except Exception as exc:
        error = exc
    receipts = backend.pop_receipts()
    if error is None:
        verdict = result.verdict.value
        rung = result.rung
        error_type = next(
            (item.error_type for item in receipts if item.error_type is not None),
            None,
        )
    else:
        verdict = "inc"
        rung = "runtime_error"
        error_type = type(error).__name__
    return {
        "schema_version": "0xreviewer-external-prediction-v1",
        "protocol_id": PROTOCOL_ID,
        "case_id": value["case_id"],
        "claim_id": value["claim"]["id"],
        "benchmark": value["benchmark"],
        "cluster_id": value["cluster_id"],
        "method_id": METHOD,
        "backbone_id": backend.id,
        "method_hash": method_hash,
        "input_sha256": value["input_sha256"],
        "verdict": verdict,
        "rung": rung,
        "evidence_level": "llm_opinion",
        "evidence_pointer": None,
        "reason_code": "adapted_cmu_paper_reviewer_output",
        "prompt_sha256": canonical_sha256(
            [item.prompt_sha256 for item in receipts]
        ),
        "response_sha256": canonical_sha256(
            [item.response_sha256 for item in receipts]
        ),
        "response_chars": sum(item.response_chars or 0 for item in receipts),
        "call_count_expected": EXPECTED_CALLS,
        "call_count_observed": len(receipts),
        "stage_error_types": [
            item.error_type for item in receipts if item.error_type is not None
        ],
        "runtime_error_type": error_type,
        "runtime_ms": round((time.perf_counter() - started) * 1000, 3),
    }


def _error_row(
    source: dict[str, Any],
    method_hash: str,
    error_type: str,
) -> dict[str, Any]:
    return {
        "schema_version": "0xreviewer-external-prediction-v1",
        "protocol_id": PROTOCOL_ID,
        "case_id": source["case_id"],
        "claim_id": source["claim"]["id"],
        "benchmark": source["benchmark"],
        "cluster_id": source["cluster_id"],
        "method_id": METHOD,
        "backbone_id": "deepseek:deepseek-v4-flash",
        "method_hash": method_hash,
        "input_sha256": source["input_sha256"],
        "verdict": "inc",
        "rung": "runtime_error",
        "evidence_level": "none",
        "evidence_pointer": None,
        "reason_code": "unhandled_reviewer_baseline_error",
        "prompt_sha256": "",
        "response_sha256": None,
        "response_chars": 0,
        "call_count_expected": EXPECTED_CALLS,
        "call_count_observed": 0,
        "stage_error_types": [error_type],
        "runtime_error_type": error_type,
        "runtime_ms": 0.0,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="benchmark")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    receipt = run_reviewer(args.root, workers=args.workers)
    print(
        json.dumps(
            {
                "status": "completed",
                "method": METHOD,
                "row_count": receipt["row_count"],
                "provider_receipt_count": receipt["provider_receipt_count"],
                "runtime_error_count": receipt["runtime_error_count"],
                "receipt_sha256": receipt["receipt_sha256"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
