"""Run the post-hoc Agent-as-a-Judge and CodeVisionary baseline extension."""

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
    frozen_file_sha256,
    read_json,
    read_jsonl,
    sha256_file,
    sha256_text,
    validate_label_free,
    write_json,
    write_jsonl,
)
from benchmark.run import (
    CallReceipt,
    _load_checkpoint,
    _save_provider_receipts,
    _verify_prepare,
)


ADDENDUM_ID = "repoexec-deveval-appworld-external-baselines-posthoc-v1"
EXTERNAL_RUN_ID = "external-cem-3bench-v2-six-methods"
EXTERNAL_METHODS = (
    "agent_as_a_judge_full_repository",
    "codevisionary_full_repository",
)
EXPECTED_CALLS = {
    "agent_as_a_judge_full_repository": 3,
    "codevisionary_full_repository": 6,
}


class MultiRecordingBackend:
    """Thread-local recorder for every stage in one multi-call baseline workflow."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.id = inner.id
        self._local = threading.local()

    def begin_case(self) -> None:
        self._local.receipts = []

    def complete(self, prompt: str, *, system: str | None = None) -> str:
        receipt = CallReceipt(
            prompt_sha256=sha256_text(prompt),
            response_sha256=None,
            response_chars=None,
            error_type=None,
        )
        try:
            output = self.inner.complete(prompt, system=system)
        except Exception as exc:
            receipt = CallReceipt(
                prompt_sha256=receipt.prompt_sha256,
                response_sha256=None,
                response_chars=None,
                error_type=type(exc).__name__,
            )
            self._receipts().append(receipt)
            raise
        receipt = CallReceipt(
            prompt_sha256=receipt.prompt_sha256,
            response_sha256=sha256_text(output),
            response_chars=len(output),
            error_type=None,
        )
        self._receipts().append(receipt)
        return output

    def pop_receipts(self) -> tuple[CallReceipt, ...]:
        values = tuple(self._receipts())
        self._local.receipts = []
        return values

    def _receipts(self) -> list[CallReceipt]:
        values = getattr(self._local, "receipts", None)
        if values is None:
            values = []
            self._local.receipts = values
        return values


def run_external_method(
    root: str | Path,
    method: str,
    *,
    workers: int = 4,
) -> dict[str, Any]:
    if method not in EXTERNAL_METHODS:
        raise ValueError(f"unsupported external method: {method}")
    bench = Path(root).resolve()
    addendum = _verify_addendum(bench)
    parent_results = bench / "results" / addendum["parent"]["run_id"]
    results = bench / "results" / EXTERNAL_RUN_ID
    inputs_path = bench / "work" / "private_inputs.jsonl"
    prepare = read_json(parent_results / "prepare_receipt.json")
    _verify_prepare(bench, inputs_path, prepare)
    inputs = read_jsonl(inputs_path)
    if len(inputs) != 144:
        raise ValueError("external baseline extension requires the complete 144-case cohort")
    for row in inputs:
        validate_label_free(row)

    method_hash = _method_hash(bench, method)
    fingerprint = canonical_sha256(
        {
            "schema_version": "0xreviewer-external-posthoc-fingerprint-v1",
            "addendum_sha256": sha256_file(bench / "external_baseline_addendum.json"),
            "method": method,
            "method_hash": method_hash,
            "private_inputs_sha256": prepare["private_inputs_sha256"],
            "requested_model": "deepseek-chat",
        }
    )
    checkpoint = bench / "work" / "checkpoints-v2" / f"{method}.jsonl"
    completed = _load_checkpoint(checkpoint, fingerprint)
    todo = [row for row in inputs if row["case_id"] not in completed]

    OpenAIBackend = import_module("0xreviewer.harness.backends").OpenAIBackend

    backend = MultiRecordingBackend(
        OpenAIBackend(
            "deepseek-chat",
            base_url="https://api.deepseek.com",
            temperature=0.0,
            timeout_s=30.0,
            max_retries=0,
            thinking="disabled",
        )
    )
    judge = _judge(method, backend)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()

    def execute(value: dict[str, Any]) -> dict[str, Any]:
        return _run_case(value, method, judge, backend, method_hash)

    if todo:
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            future_to_input = {pool.submit(execute, row): row for row in todo}
            for future in as_completed(future_to_input):
                source = future_to_input[future]
                try:
                    prediction = future.result()
                except Exception as exc:  # preserve the complete denominator
                    prediction = _unhandled_error_row(
                        source,
                        method,
                        method_hash,
                        type(exc).__name__,
                    )
                wrapper = {
                    "schema_version": "0xreviewer-external-checkpoint-v1",
                    "fingerprint": fingerprint,
                    "row": prediction,
                }
                with lock:
                    with checkpoint.open("a", encoding="utf-8", newline="\n") as stream:
                        stream.write(
                            json.dumps(wrapper, ensure_ascii=False, sort_keys=True) + "\n"
                        )
                        stream.flush()
                    completed[source["case_id"]] = prediction

    expected_ids = {row["case_id"] for row in inputs}
    if set(completed) != expected_ids:
        raise ValueError(f"{method} checkpoint does not cover the complete cohort")
    rows = [
        completed[row["case_id"]]
        for row in sorted(inputs, key=lambda item: item["case_id"])
    ]
    predictions_path = results / "predictions" / f"{method}.jsonl"
    write_jsonl(predictions_path, rows)
    provider_path, provider_summary = _save_provider_receipts(
        results,
        method,
        fingerprint,
        backend.inner.request_receipts,
    )
    receipt = {
        "schema_version": "0xreviewer-external-posthoc-method-receipt-v1",
        "addendum_id": ADDENDUM_ID,
        "protocol_id": PROTOCOL_ID,
        "run_id": EXTERNAL_RUN_ID,
        "parent_run_id": addendum["parent"]["run_id"],
        "parent_prediction_seal_sha256": addendum["parent"]["prediction_seal_sha256"],
        "method": method,
        "judge_id": judge.id,
        "backbone_id": backend.id,
        "requested_model": "deepseek-chat",
        "method_hash": method_hash,
        "fingerprint": fingerprint,
        "input_sha256": prepare["private_inputs_sha256"],
        "predictions_sha256": sha256_file(predictions_path),
        "provider_receipts_sha256": sha256_file(provider_path),
        "row_count": len(rows),
        "calls_per_case_expected": EXPECTED_CALLS[method],
        "workflow_calls_observed": sum(row["call_count_observed"] for row in rows),
        "complete_workflow_count": sum(
            row["call_count_observed"] == EXPECTED_CALLS[method]
            and row["runtime_error_type"] is None
            for row in rows
        ),
        "runtime_error_count": sum(row["runtime_error_type"] is not None for row in rows),
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "provider_response_content_retained": False,
        "provider_response_hash_retained": True,
        **provider_summary,
    }
    receipt["receipt_sha256"] = canonical_sha256(receipt)
    write_json(results / "receipts" / f"{method}.json", receipt)
    _seal_external_if_complete(bench)
    return receipt


def _run_case(
    value: dict[str, Any],
    method: str,
    judge: Any,
    backend: MultiRecordingBackend,
    method_hash: str,
) -> dict[str, Any]:
    _schema = import_module("0xreviewer.schema")
    Claim = _schema.Claim
    Submission = _schema.Submission

    started = time.perf_counter()
    claim = Claim.model_validate(value["claim"])
    submission = Submission.model_validate(value["submission"])
    backend.begin_case()
    error: Exception | None = None
    result: Any = None
    try:
        result = judge.judge(submission, claim)
    except Exception as exc:
        error = exc
    receipts = backend.pop_receipts()
    prompt_chain = canonical_sha256([item.prompt_sha256 for item in receipts])
    response_chain = canonical_sha256([item.response_sha256 for item in receipts])
    if error is not None:
        verdict = "inc"
        rung = "runtime_error"
        reason = "external_baseline_workflow_error"
        error_type = type(error).__name__
    else:
        verdict = result.verdict.value
        rung = result.rung
        reason = "non_authoritative_external_baseline_output"
        error_type = next(
            (item.error_type for item in receipts if item.error_type is not None),
            None,
        )
    return {
        "schema_version": "0xreviewer-external-prediction-v1",
        "addendum_id": ADDENDUM_ID,
        "protocol_id": PROTOCOL_ID,
        "case_id": value["case_id"],
        "claim_id": value["claim"]["id"],
        "benchmark": value["benchmark"],
        "cluster_id": value["cluster_id"],
        "method_id": method,
        "backbone_id": backend.id,
        "method_hash": method_hash,
        "input_sha256": value["input_sha256"],
        "verdict": verdict,
        "rung": rung,
        "evidence_level": "llm_opinion",
        "evidence_pointer": None,
        "reason_code": reason,
        "prompt_sha256": prompt_chain,
        "response_sha256": response_chain,
        "response_chars": sum(item.response_chars or 0 for item in receipts),
        "call_count_expected": EXPECTED_CALLS[method],
        "call_count_observed": len(receipts),
        "stage_error_types": [
            item.error_type for item in receipts if item.error_type is not None
        ],
        "runtime_error_type": error_type,
        "runtime_ms": round((time.perf_counter() - started) * 1000, 3),
    }


def _unhandled_error_row(
    source: dict[str, Any],
    method: str,
    method_hash: str,
    error_type: str,
) -> dict[str, Any]:
    return {
        "schema_version": "0xreviewer-external-prediction-v1",
        "addendum_id": ADDENDUM_ID,
        "protocol_id": PROTOCOL_ID,
        "case_id": source["case_id"],
        "claim_id": source["claim"]["id"],
        "benchmark": source["benchmark"],
        "cluster_id": source["cluster_id"],
        "method_id": method,
        "backbone_id": "deepseek:deepseek-chat",
        "method_hash": method_hash,
        "input_sha256": source["input_sha256"],
        "verdict": "inc",
        "rung": "runtime_error",
        "evidence_level": "none",
        "evidence_pointer": None,
        "reason_code": "unhandled_external_baseline_error",
        "prompt_sha256": "",
        "response_sha256": None,
        "response_chars": None,
        "call_count_expected": EXPECTED_CALLS[method],
        "call_count_observed": 0,
        "stage_error_types": [error_type],
        "runtime_error_type": error_type,
        "runtime_ms": 0.0,
    }


def _judge(method: str, backend: MultiRecordingBackend) -> Any:
    _external_judges = import_module("0xreviewer.baselines.external_judges")
    AgentAsJudgeFullRepositoryBaseline = _external_judges.AgentAsJudgeFullRepositoryBaseline
    CodeVisionaryFullRepositoryBaseline = _external_judges.CodeVisionaryFullRepositoryBaseline

    if method == "agent_as_a_judge_full_repository":
        return AgentAsJudgeFullRepositoryBaseline(backend)
    if method == "codevisionary_full_repository":
        return CodeVisionaryFullRepositoryBaseline(backend)
    raise ValueError(f"unsupported external method: {method}")


def _verify_addendum(bench: Path) -> dict[str, Any]:
    path = bench / "external_baseline_addendum.json"
    addendum = read_json(path)
    if (
        addendum["addendum_id"] != ADDENDUM_ID
        or addendum["run_id"] != EXTERNAL_RUN_ID
        or addendum["status"] != "frozen_before_external_baseline_prediction"
    ):
        raise ValueError("unexpected external baseline addendum")
    repo = bench.parent
    parent = addendum["parent"]
    expected_files = {
        bench / "protocol.json": parent["protocol_sha256"],
        bench / "results" / parent["run_id"] / "prepare_receipt.json": parent[
            "prepare_receipt_file_sha256"
        ],
        bench / "results" / parent["run_id"] / "prediction_seal.json": parent[
            "prediction_seal_file_sha256"
        ],
    }
    expected_files.update(
        {
            repo / relative: expected
            for relative, expected in addendum["shared_implementation"].items()
        }
    )
    for method in EXTERNAL_METHODS:
        expected_files.update(
            {
                repo / relative: expected
                for relative, expected in addendum["methods"][method][
                    "prompt_hashes"
                ].items()
            }
        )
    for target, expected in expected_files.items():
        if frozen_file_sha256(repo, target.relative_to(repo).as_posix()) != expected:
            raise ValueError(f"addendum-bound file changed: {target}")
    parent_seal = read_json(
        bench / "results" / parent["run_id"] / "prediction_seal.json"
    )
    if parent_seal["seal_sha256"] != parent["prediction_seal_sha256"]:
        raise ValueError("parent prediction seal identity mismatch")
    return addendum


def _method_hash(bench: Path, method: str) -> str:
    repo = bench.parent
    addendum = read_json(bench / "external_baseline_addendum.json")
    paths = [
        Path(__file__),
        bench / "common.py",
        bench / "external_baseline_addendum.json",
    ]
    paths.extend(repo / relative for relative in addendum["shared_implementation"])
    paths.extend(
        repo / relative
        for relative in addendum["methods"][method]["prompt_hashes"]
    )
    return canonical_sha256(
        [
            (path.relative_to(repo).as_posix(), sha256_file(path))
            for path in sorted(paths)
        ]
    )


def _seal_external_if_complete(bench: Path) -> dict[str, Any] | None:
    results = bench / "results" / EXTERNAL_RUN_ID
    addendum = _verify_addendum(bench)
    receipts: dict[str, dict[str, Any]] = {}
    for method in EXTERNAL_METHODS:
        receipt_path = results / "receipts" / f"{method}.json"
        if not receipt_path.is_file():
            return None
        receipt = read_json(receipt_path)
        expected = receipt.pop("receipt_sha256")
        if canonical_sha256(receipt) != expected:
            raise ValueError(f"external method receipt self-hash mismatch: {method}")
        receipt["receipt_sha256"] = expected
        prediction_path = results / "predictions" / f"{method}.jsonl"
        if sha256_file(prediction_path) != receipt["predictions_sha256"]:
            raise ValueError(f"external prediction hash mismatch: {method}")
        receipts[method] = receipt
    seal = {
        "schema_version": "0xreviewer-external-posthoc-prediction-seal-v1",
        "addendum_id": ADDENDUM_ID,
        "protocol_id": PROTOCOL_ID,
        "run_id": EXTERNAL_RUN_ID,
        "parent_run_id": addendum["parent"]["run_id"],
        "parent_prediction_seal_sha256": addendum["parent"]["prediction_seal_sha256"],
        "sealed_at_utc": datetime.now(timezone.utc).isoformat(),
        "methods": {
            method: {
                "predictions_sha256": receipt["predictions_sha256"],
                "provider_receipts_sha256": receipt["provider_receipts_sha256"],
                "row_count": receipt["row_count"],
                "receipt_sha256": receipt["receipt_sha256"],
            }
            for method, receipt in receipts.items()
        },
        "gold_loaded_during_prediction": False,
        "post_hoc_extension_disclosed": True,
    }
    seal["seal_sha256"] = canonical_sha256(seal)
    write_json(results / "external_prediction_seal.json", seal)
    return seal


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="benchmark")
    parser.add_argument(
        "--method",
        action="append",
        choices=EXTERNAL_METHODS,
        required=True,
    )
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    receipts = [
        run_external_method(args.root, method, workers=args.workers)
        for method in dict.fromkeys(args.method)
    ]
    print(
        json.dumps(
            {
                "status": "completed",
                "methods": [receipt["method"] for receipt in receipts],
                "receipt_sha256": [
                    receipt["receipt_sha256"] for receipt in receipts
                ],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
