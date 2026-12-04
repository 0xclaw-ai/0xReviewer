"""Run 0xReviewer and native DeepSeek baselines on sealed external inputs."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib import import_module
import json
from pathlib import Path
import threading
import time
from typing import Any

from benchmark.common import (
    PROTOCOL_ID,
    RUN_ID,
    canonical_sha256,
    dependency_aliases,
    frozen_file_sha256,
    original_layout,
    read_json,
    read_jsonl,
    sha256_file,
    sha256_text,
    validate_label_free,
    write_json,
    write_jsonl,
)


METHODS = (
    "0xreviewer_atomic",
    "deepseek_text_only",
    "deepseek_metadata",
    "deepseek_readonly_agent",
)
DEEPSEEK_METHODS = METHODS[1:]


@dataclass(frozen=True)
class CallReceipt:
    prompt_sha256: str
    response_sha256: str | None
    response_chars: int | None
    error_type: str | None


class RecordingBackend:
    """Thread-local hash recorder around the repository's native provider backend."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.id = inner.id
        self._local = threading.local()

    def complete(self, prompt: str, *, system: str | None = None) -> str:
        prompt_hash = sha256_text(prompt)
        try:
            output = self.inner.complete(prompt, system=system)
        except Exception as exc:
            self._local.receipt = CallReceipt(
                prompt_sha256=prompt_hash,
                response_sha256=None,
                response_chars=None,
                error_type=type(exc).__name__,
            )
            raise
        self._local.receipt = CallReceipt(
            prompt_sha256=prompt_hash,
            response_sha256=sha256_text(output),
            response_chars=len(output),
            error_type=None,
        )
        return output

    def pop_receipt(self) -> CallReceipt | None:
        value = getattr(self._local, "receipt", None)
        self._local.receipt = None
        return value


def run_method(
    root: str | Path,
    method: str,
    *,
    workers: int = 4,
) -> dict[str, Any]:
    if method not in METHODS:
        raise ValueError(f"unsupported method {method!r}; choose from {METHODS}")
    bench = Path(root).resolve()
    results = bench / "results" / RUN_ID
    work = bench / "work"
    inputs_path = work / "private_inputs.jsonl"
    prepare_receipt = read_json(results / "prepare_receipt.json")
    _verify_prepare(bench, inputs_path, prepare_receipt)
    inputs = read_jsonl(inputs_path)
    for row in inputs:
        validate_label_free(row)
    if len(inputs) != 144:
        raise ValueError("external prediction input must contain exactly 144 rows")

    method_hash = _method_hash(bench, method)
    fingerprint = canonical_sha256(
        {
            "schema_version": "0xreviewer-external-prediction-fingerprint-v1",
            "protocol_id": PROTOCOL_ID,
            "method": method,
            "method_hash": method_hash,
            "private_inputs_sha256": prepare_receipt["private_inputs_sha256"],
            "model": "deepseek-chat" if method in DEEPSEEK_METHODS else "deterministic",
        }
    )
    checkpoint = work / "checkpoints" / f"{method}.jsonl"
    completed = _load_checkpoint(checkpoint, fingerprint)
    todo = [row for row in inputs if row["case_id"] not in completed]

    backend: RecordingBackend | None = None
    judge: Any = None
    if method in DEEPSEEK_METHODS:
        OpenAIBackend = import_module("0xreviewer.harness.backends").OpenAIBackend

        backend = RecordingBackend(
            OpenAIBackend(
                "deepseek-chat",
                base_url="https://api.deepseek.com",
                temperature=0.0,
                timeout_s=30.0,
                max_retries=0,
                thinking="disabled",
            )
        )
        judge = _deepseek_judge(method, backend)

    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()

    def execute(value: dict[str, Any]) -> dict[str, Any]:
        if method == "0xreviewer_atomic":
            return _run_0xreviewer(value, method_hash)
        assert backend is not None and judge is not None
        return _run_deepseek(value, method, judge, backend, method_hash)

    if todo:
        max_workers = 1 if method == "0xreviewer_atomic" else max(1, workers)
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            future_to_id = {pool.submit(execute, row): row["case_id"] for row in todo}
            for future in as_completed(future_to_id):
                case = future_to_id[future]
                try:
                    prediction = future.result()
                except Exception as exc:  # fail closed while preserving denominator
                    source = next(row for row in inputs if row["case_id"] == case)
                    prediction = _error_row(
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
                        stream.write(json.dumps(wrapper, ensure_ascii=False, sort_keys=True) + "\n")
                        stream.flush()
                    completed[case] = prediction

    if set(completed) != {row["case_id"] for row in inputs}:
        raise ValueError(f"{method} checkpoint does not cover the complete input cohort")
    rows = [completed[row["case_id"]] for row in sorted(inputs, key=lambda item: item["case_id"])]
    predictions_path = results / "predictions" / f"{method}.jsonl"
    write_jsonl(predictions_path, rows)
    receipt = {
        "schema_version": "0xreviewer-external-method-receipt-v1",
        "protocol_id": PROTOCOL_ID,
        "run_id": RUN_ID,
        "method": method,
        "backbone_id": (
            "deterministic:repository-evidence-survey"
            if method == "0xreviewer_atomic"
            else "deepseek:deepseek-chat"
        ),
        "method_hash": method_hash,
        "fingerprint": fingerprint,
        "input_sha256": prepare_receipt["private_inputs_sha256"],
        "predictions_sha256": sha256_file(predictions_path),
        "row_count": len(rows),
        "runtime_error_count": sum(row["runtime_error_type"] is not None for row in rows),
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "provider_response_content_retained": False,
        "provider_response_hash_retained": method in DEEPSEEK_METHODS,
    }
    if backend is not None:
        provider_path, provider_summary = _save_provider_receipts(
            results,
            method,
            fingerprint,
            backend.inner.request_receipts,
        )
        receipt.update(provider_summary)
        receipt["provider_receipts_sha256"] = sha256_file(provider_path)
    receipt["receipt_sha256"] = canonical_sha256(receipt)
    write_json(results / "receipts" / f"{method}.json", receipt)
    _seal_if_complete(bench)
    return receipt


def _save_provider_receipts(
    results: Path,
    method: str,
    fingerprint: str,
    current: tuple[dict[str, Any], ...],
) -> tuple[Path, dict[str, Any]]:
    """Persist secret-free native backend receipts, merging a resumed run."""

    path = results / "receipts" / f"{method}.provider.jsonl"
    rows = read_jsonl(path) if path.is_file() else []
    rows.extend(
        {
            "schema_version": "0xreviewer-external-provider-receipt-v1",
            "fingerprint": fingerprint,
            "method": method,
            **item,
        }
        for item in current
    )
    unique: dict[tuple[Any, ...], dict[str, Any]] = {}
    for row in rows:
        if row.get("fingerprint") != fingerprint:
            continue
        key = (
            row.get("prompt_sha256"),
            row.get("response_sha256"),
            row.get("status"),
            row.get("started_at_utc"),
        )
        unique[key] = row
    ordered = sorted(
        unique.values(),
        key=lambda row: (
            str(row.get("started_at_utc", "")),
            str(row.get("prompt_sha256", "")),
        ),
    )
    write_jsonl(path, ordered)
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    for row in ordered:
        value = row.get("usage")
        if not isinstance(value, dict):
            continue
        for key in usage:
            count = value.get(key)
            if isinstance(count, int):
                usage[key] += count
    return path, {
        "provider_receipt_count": len(ordered),
        "provider_completed_count": sum(row.get("status") == "completed" for row in ordered),
        "provider_error_count": sum(row.get("status") == "error" for row in ordered),
        "provider_response_models": sorted(
            {
                str(row["provider_response_model"])
                for row in ordered
                if row.get("provider_response_model")
            }
        ),
        "usage": usage,
    }


def _run_0xreviewer(value: dict[str, Any], method_hash: str) -> dict[str, Any]:
    EvidenceQueryAtom = import_module("0xreviewer.claims.evidence_query").EvidenceQueryAtom
    _evidence_completeness = import_module("0xreviewer.eg.evidence_completeness")
    inspect_python_evidence = _evidence_completeness.inspect_python_evidence
    _repository_survey = import_module("0xreviewer.eg.repository_survey")
    EvidenceLevel = _repository_survey.EvidenceLevel
    RepositoryEvidenceSurveyor = _repository_survey.RepositoryEvidenceSurveyor
    _schema = import_module("0xreviewer.schema")
    Claim = _schema.Claim
    Submission = _schema.Submission

    started = time.perf_counter()
    claim = Claim.model_validate(value["claim"])
    submission = Submission.model_validate(value["submission"])
    source_path = Path(submission.repo_path or "") / "main.py"
    verdict = "inc"
    rung = "static"
    evidence_level = "missing"
    pointer = ""
    reason = "evidence_completeness_source_unavailable"
    try:
        source = source_path.read_text(encoding="utf-8")
    except OSError:
        source = None
    declared_scope = submission.meta.get("evidence_scope")
    if declared_scope is None and value.get("protected_source") is True:
        # Backward-compatible binding for the already sealed label-free trajectory inputs.
        # The generic contract remains explicit: protected whole-module evidence is module
        # scoped, while ordinary callable artifacts must bind their declared demo anchor.
        declared_scope = "module"
    completeness = inspect_python_evidence(
        source,
        claim.demo_anchor,
        scope=declared_scope,
        pointer="main.py",
    )
    pointer = completeness.pointer
    reason = completeness.reason_code
    if completeness.complete:
        atom = EvidenceQueryAtom(
            name=claim.dependency,
            aliases=dependency_aliases(claim.dependency),
        )
        survey = RepositoryEvidenceSurveyor().survey(
            submission,
            (atom,),
            claim=claim,
        )
        route_complete = "main.py" in survey.entry_files and len(survey.atoms) == 1
        if route_complete:
            observed = survey.atoms[0]
            evidence_level = observed.level.name.casefold()
            pointer = observed.best.pointer if observed.best is not None else ""
            if observed.level >= EvidenceLevel.REPO_INVOKED:
                if observed.non_production_only or survey.contribution_defects:
                    verdict = "part"
                    reason = "invocation is non-production-only or has a contribution defect"
                else:
                    verdict = "sup"
                    reason = "deterministic invocation evidence in the complete candidate artifact"
            else:
                # The completeness gate has bound the declared target/module and the survey
                # has covered its declared entry route. Only now can absence authorize CEM.
                verdict = "cem"
                reason = "complete_bound_target_lacks_deterministic_invocation"
        else:
            reason = "evidence_completeness_route_incomplete"
    return {
        "schema_version": "0xreviewer-external-prediction-v1",
        "protocol_id": PROTOCOL_ID,
        "case_id": value["case_id"],
        "claim_id": value["claim"]["id"],
        "benchmark": value["benchmark"],
        "cluster_id": value["cluster_id"],
        "method_id": "0xreviewer_atomic",
        "backbone_id": "deterministic:repository-evidence-survey",
        "method_hash": method_hash,
        "input_sha256": value["input_sha256"],
        "verdict": verdict,
        "rung": rung,
        "evidence_level": evidence_level,
        "evidence_pointer": pointer,
        "reason_code": reason,
        "prompt_sha256": sha256_text(
            f"{PROTOCOL_ID}|{value['input_sha256']}|0xreviewer_atomic"
        ),
        "response_sha256": None,
        "response_chars": None,
        "runtime_error_type": None,
        "runtime_ms": round((time.perf_counter() - started) * 1000, 3),
    }


def _run_deepseek(
    value: dict[str, Any],
    method: str,
    judge: Any,
    backend: RecordingBackend,
    method_hash: str,
) -> dict[str, Any]:
    _schema = import_module("0xreviewer.schema")
    Claim = _schema.Claim
    Submission = _schema.Submission

    started = time.perf_counter()
    claim = Claim.model_validate(value["claim"])
    submission = Submission.model_validate(value["submission"])
    try:
        result = judge.judge(submission, claim)
        receipt = backend.pop_receipt()
        return {
            "schema_version": "0xreviewer-external-prediction-v1",
            "protocol_id": PROTOCOL_ID,
            "case_id": value["case_id"],
            "claim_id": value["claim"]["id"],
            "benchmark": value["benchmark"],
            "cluster_id": value["cluster_id"],
            "method_id": method,
            "backbone_id": backend.id,
            "method_hash": method_hash,
            "input_sha256": value["input_sha256"],
            "verdict": result.verdict.value,
            "rung": result.rung,
            "evidence_level": "llm_opinion",
            "evidence_pointer": None,
            "reason_code": "non_authoritative_baseline_output",
            "prompt_sha256": receipt.prompt_sha256 if receipt else "",
            "response_sha256": receipt.response_sha256 if receipt else None,
            "response_chars": receipt.response_chars if receipt else None,
            "runtime_error_type": receipt.error_type if receipt else None,
            "runtime_ms": round((time.perf_counter() - started) * 1000, 3),
        }
    except Exception as exc:
        receipt = backend.pop_receipt()
        return {
            "schema_version": "0xreviewer-external-prediction-v1",
            "protocol_id": PROTOCOL_ID,
            "case_id": value["case_id"],
            "claim_id": value["claim"]["id"],
            "benchmark": value["benchmark"],
            "cluster_id": value["cluster_id"],
            "method_id": method,
            "backbone_id": backend.id,
            "method_hash": method_hash,
            "input_sha256": value["input_sha256"],
            "verdict": "inc",
            "rung": "runtime_error",
            "evidence_level": "none",
            "evidence_pointer": None,
            "reason_code": "provider_or_baseline_runtime_error",
            "prompt_sha256": receipt.prompt_sha256 if receipt else "",
            "response_sha256": receipt.response_sha256 if receipt else None,
            "response_chars": receipt.response_chars if receipt else None,
            "runtime_error_type": type(exc).__name__,
            "runtime_ms": round((time.perf_counter() - started) * 1000, 3),
        }


def _deepseek_judge(method: str, backend: RecordingBackend) -> Any:
    if method == "deepseek_text_only":
        TextLLMJudge = import_module("0xreviewer.baselines.text_llm").TextLLMJudge

        return TextLLMJudge(backend)
    if method == "deepseek_metadata":
        MetadataLLMJudge = import_module("0xreviewer.baselines.metadata_llm").MetadataLLMJudge

        return MetadataLLMJudge(backend)
    if method == "deepseek_readonly_agent":
        ReadOnlyAgentJudge = import_module("0xreviewer.baselines.readonly_agent").ReadOnlyAgentJudge

        return ReadOnlyAgentJudge(backend)
    raise ValueError(f"not a DeepSeek baseline: {method}")


def _verify_prepare(
    bench: Path,
    inputs_path: Path,
    receipt: dict[str, Any],
) -> None:
    if receipt["protocol_id"] != PROTOCOL_ID:
        raise ValueError("prepare receipt protocol mismatch")
    expected_receipt = receipt.pop("receipt_sha256")
    try:
        if canonical_sha256(receipt) != expected_receipt:
            raise ValueError("prepare receipt self-hash mismatch")
    finally:
        receipt["receipt_sha256"] = expected_receipt
    if sha256_file(bench / "protocol.json") != receipt["protocol_sha256"]:
        raise ValueError("protocol changed after input preparation")
    if sha256_file(inputs_path) != receipt["private_inputs_sha256"]:
        raise ValueError("private label-free inputs changed after preparation")


def _method_hash(bench: Path, method: str) -> str:
    repo = bench.parent
    paths = [Path(__file__), bench / "common.py", bench / "protocol.json"]
    if method == "0xreviewer_atomic":
        paths.extend(
            (
                repo / "0xreviewer" / "eg" / "repository_survey.py",
                repo / "0xreviewer" / "eg" / "evidence_completeness.py",
                repo / "0xreviewer" / "claims" / "evidence_query.py",
            )
        )
    else:
        stem = {
            "deepseek_text_only": "text_llm",
            "deepseek_metadata": "metadata_llm",
            "deepseek_readonly_agent": "readonly_agent",
        }[method]
        prompt = {
            "deepseek_text_only": "text_llm.txt",
            "deepseek_metadata": "metadata_llm.txt",
            "deepseek_readonly_agent": "readonly_agent.txt",
        }[method]
        paths.extend(
            (
                repo / "0xreviewer" / "baselines" / f"{stem}.py",
                repo / "0xreviewer" / "baselines" / "prompts" / prompt,
                repo / "0xreviewer" / "harness" / "backends.py",
            )
        )
    # Sealed receipts bind the pre-release layout; see common.frozen_file_sha256.
    names = [original_layout(path.relative_to(repo).as_posix()) for path in paths]
    return canonical_sha256([(name, frozen_file_sha256(repo, name)) for name in names])


def _load_checkpoint(path: Path, fingerprint: str) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        return {}
    output: dict[str, dict[str, Any]] = {}
    for wrapper in read_jsonl(path):
        if (
            wrapper.get("schema_version") != "0xreviewer-external-checkpoint-v1"
            or wrapper.get("fingerprint") != fingerprint
        ):
            continue
        row = wrapper["row"]
        case = str(row["case_id"])
        if case in output and output[case] != row:
            raise ValueError(f"conflicting checkpoint rows for {case}")
        output[case] = row
    return output


def _error_row(
    source: dict[str, Any],
    method: str,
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
        "method_id": method,
        "backbone_id": "deterministic" if method == "0xreviewer_atomic" else "deepseek:deepseek-chat",
        "method_hash": method_hash,
        "input_sha256": source["input_sha256"],
        "verdict": "inc",
        "rung": "runtime_error",
        "evidence_level": "none",
        "evidence_pointer": None,
        "reason_code": "unhandled_runtime_error",
        "prompt_sha256": "",
        "response_sha256": None,
        "response_chars": None,
        "runtime_error_type": error_type,
        "runtime_ms": 0.0,
    }


def _seal_if_complete(bench: Path) -> dict[str, Any] | None:
    results = bench / "results" / RUN_ID
    receipts: dict[str, dict[str, Any]] = {}
    for method in METHODS:
        path = results / "receipts" / f"{method}.json"
        if not path.is_file():
            return None
        value = read_json(path)
        expected = value.pop("receipt_sha256")
        if canonical_sha256(value) != expected:
            raise ValueError(f"method receipt self-hash mismatch: {method}")
        value["receipt_sha256"] = expected
        prediction = results / "predictions" / f"{method}.jsonl"
        if sha256_file(prediction) != value["predictions_sha256"]:
            raise ValueError(f"prediction hash mismatch: {method}")
        receipts[method] = value
    seal = {
        "schema_version": "0xreviewer-external-prediction-seal-v1",
        "protocol_id": PROTOCOL_ID,
        "run_id": RUN_ID,
        "sealed_at_utc": datetime.now(timezone.utc).isoformat(),
        "methods": {
            method: {
                "predictions_sha256": value["predictions_sha256"],
                "row_count": value["row_count"],
                "receipt_sha256": value["receipt_sha256"],
            }
            for method, value in receipts.items()
        },
        "gold_loaded_during_prediction": False,
    }
    seal["seal_sha256"] = canonical_sha256(seal)
    write_json(results / "prediction_seal.json", seal)
    return seal


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="benchmark")
    parser.add_argument("--method", action="append", choices=METHODS, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    receipts = [
        run_method(args.root, method, workers=args.workers)
        for method in dict.fromkeys(args.method)
    ]
    print(
        json.dumps(
            {
                "status": "completed",
                "methods": [receipt["method"] for receipt in receipts],
                "receipt_sha256": [receipt["receipt_sha256"] for receipt in receipts],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
