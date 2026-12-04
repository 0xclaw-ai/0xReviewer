"""Prepare sealed, label-free external benchmark inputs and separate deterministic gold."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Any
from urllib.parse import urlsplit

from benchmark.common import (
    PROTOCOL_ID,
    RUN_ID,
    SAMPLE_SIZE,
    artifact_hash,
    build_deveval_function,
    calls_dependency,
    canonical_sha256,
    case_id,
    dependency_aliases,
    extract_python_blocks,
    extract_python_function,
    opaque_id,
    read_json,
    read_jsonl,
    repoexec_reference_dependencies,
    selection_key,
    sha256_file,
    sha256_text,
    validate_label_free,
    write_json,
    write_jsonl,
)


@dataclass(frozen=True)
class Eligible:
    benchmark: str
    native_id: str
    dependency: str
    cluster: str
    payload: dict[str, Any]


def prepare(root: str | Path) -> dict[str, Any]:
    bench = Path(root).resolve()
    protocol_path = bench / "protocol.json"
    upstream_path = bench / "upstream_manifest.json"
    protocol = read_json(protocol_path)
    if protocol["protocol_id"] != PROTOCOL_ID:
        raise ValueError("unexpected external benchmark protocol")

    work = bench / "work"
    cases_root = work / "cases"
    results = bench / "results" / RUN_ID
    work.mkdir(parents=True, exist_ok=True)
    cases_root.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)

    all_cases: list[dict[str, Any]] = []
    all_gold: list[dict[str, Any]] = []
    upstream_evidence: dict[str, Any] = {}
    for name, builder in (
        ("repoexec", _prepare_repoexec),
        ("deveval", _prepare_deveval),
        ("appworld", _prepare_appworld),
    ):
        cases, gold, evidence = builder(bench, cases_root)
        if len(cases) != SAMPLE_SIZE or len(gold) != SAMPLE_SIZE:
            raise ValueError(f"{name} must produce exactly {SAMPLE_SIZE} cases")
        all_cases.extend(cases)
        all_gold.extend(gold)
        upstream_evidence[name] = evidence

    ids = [str(row["case_id"]) for row in all_cases]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate external benchmark case IDs")
    if {row["case_id"] for row in all_gold} != set(ids):
        raise ValueError("gold and label-free input IDs differ")
    for row in all_cases:
        validate_label_free(row)

    private_inputs = work / "private_inputs.jsonl"
    gold_path = bench / "labels" / "gold.jsonl"
    public_manifest_path = results / "input_manifest.jsonl"
    write_jsonl(private_inputs, sorted(all_cases, key=lambda row: row["case_id"]))
    write_jsonl(gold_path, sorted(all_gold, key=lambda row: row["case_id"]))
    public_rows = [_public_input(row) for row in all_cases]
    write_jsonl(public_manifest_path, sorted(public_rows, key=lambda row: row["case_id"]))

    receipt = {
        "schema_version": "0xreviewer-external-prepare-receipt-v1",
        "protocol_id": PROTOCOL_ID,
        "run_id": RUN_ID,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_sha256": sha256_file(protocol_path),
        "upstream_manifest_sha256": sha256_file(upstream_path),
        "private_inputs_sha256": sha256_file(private_inputs),
        "gold_commitment_sha256": sha256_file(gold_path),
        "public_input_manifest_sha256": sha256_file(public_manifest_path),
        "row_count": len(all_cases),
        "benchmark_counts": dict(sorted(Counter(row["benchmark"] for row in all_cases).items())),
        "forbidden_annotation_fields_absent": True,
        "upstream_evidence": upstream_evidence,
    }
    receipt["receipt_sha256"] = canonical_sha256(receipt)
    write_json(results / "prepare_receipt.json", receipt)
    return receipt


def _prepare_repoexec(
    bench: Path, cases_root: Path
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    from datasets import Dataset, config as datasets_config

    vendor = bench / "vendor" / "RepoExec"
    revision = "42bdbd800720bdbdd1f00b98ce88fee5557d6e2e"
    local_arrow = vendor / "dataset" / "repo_exec-full_context.arrow"
    cached_arrow = (
        Path(datasets_config.HF_DATASETS_CACHE)
        / "Fsoft-AIC___repo_exec"
        / "default"
        / "0.0.0"
        / revision
        / "repo_exec-full_context.arrow"
    )
    arrow_path = local_arrow if local_arrow.is_file() else cached_arrow
    if not arrow_path.is_file():
        raise ValueError(
            "RepoExec Arrow data is missing; download the pinned dataset before preparation"
        )
    dataset = Dataset.from_file(str(arrow_path))
    execution_dir = (
        vendor
        / "results"
        / "examples"
        / "execution_rs"
        / "repoexec-full-context"
        / "BasePrompt-phi-2"
    )
    execution: dict[int, dict[str, Any]] = {}
    for path in execution_dir.glob("results_*.jsonl"):
        for row in read_jsonl(path):
            if int(row["prediction_id"]) == 0:
                execution[int(row["task_id"])] = row
                break

    eligible: list[Eligible] = []
    # RepoExec execution artifacts key ``task_id`` by dataset row position. The dataset's
    # ``id`` field is an upstream source identifier and is not the execution-row key.
    for task_id, item in enumerate(dataset):
        result = execution.get(task_id)
        if result is None:
            continue
        reference = extract_python_function(str(item["solution"]), str(item["entry_point"]))
        if reference is None:
            continue
        dependencies = repoexec_reference_dependencies(
            str(item["prompt"]),
            reference,
            str(item["entry_point"]),
        )
        for dependency in dependencies:
            eligible.append(
                Eligible(
                    benchmark="repoexec",
                    native_id=str(task_id),
                    dependency=dependency,
                    cluster=str(item["project"]),
                    payload={"item": dict(item), "result": result},
                )
            )
    selected = _select(eligible)
    cases: list[dict[str, Any]] = []
    gold: list[dict[str, Any]] = []
    for value in selected:
        item = value.payload["item"]
        result = value.payload["result"]
        cid = case_id(value.benchmark, value.native_id, value.dependency)
        source = extract_python_function(str(result["generation"]), str(item["entry_point"]))
        label = "inc"
        reason = "candidate_function_unrecoverable"
        if source is not None:
            invoked = calls_dependency(source, value.dependency)
            if invoked is True:
                label, reason = "sup", "candidate_direct_call"
            elif invoked is False:
                label, reason = "cem", "complete_candidate_missing_direct_call"
        repo = cases_root / cid
        repo.mkdir(parents=True, exist_ok=True)
        (repo / "main.py").write_text(source or "# candidate function unavailable\n", encoding="utf-8")
        (repo / "context.txt").write_text(str(item["prompt"]), encoding="utf-8")
        requirement = str(item.get("docstring") or item.get("original_docstring") or "")
        (repo / "README.md").write_text(requirement + "\n", encoding="utf-8")
        cases.append(
            _case_row(
                cid=cid,
                benchmark=value.benchmark,
                native_id=value.native_id,
                cluster=value.cluster,
                dependency=value.dependency,
                repo=repo,
                pitch=requirement,
                readme=requirement,
                demo_anchor=str(item["entry_point"]),
                project=str(item["project"]),
                split="full_context",
                protected=False,
                evidence_scope="callable",
            )
        )
        gold.append(
            _gold_row(
                cid,
                value,
                label,
                reason,
                source or "",
                native_success=bool(result.get("passed")),
            )
        )
    return cases, gold, {
        "dataset_revision": revision,
        "dataset_arrow_sha256": sha256_file(arrow_path),
        "dataset_rows": len(dataset),
        "execution_tasks_with_prediction_0": len(execution),
        "eligible_atomic_claims": len(eligible),
        "selected": len(cases),
        "source_sha256": sha256_file(
            vendor
            / "results"
            / "examples"
            / "predictions"
            / "repoexec-full-context"
            / "BasePrompt-phi-2"
            / "generations.json"
        ),
    }


def _prepare_deveval(
    bench: Path, cases_root: Path
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    vendor = bench / "vendor" / "DevEval"
    metadata_path = vendor / "data" / "data.jsonl"
    prompt_path = vendor / "Experiments" / "prompt" / "LM_prompt_elements.jsonl"
    completion_path = (
        vendor
        / "Experiments"
        / "model_prediction"
        / "local_infilling"
        / "gpt-4-1106-preview_greedy"
        / "completion.jsonl"
    )
    metadata = {str(row["namespace"]): row for row in read_jsonl(metadata_path)}
    prompts = {str(row["namespace"]): row for row in read_jsonl(prompt_path)}
    completions: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(completion_path):
        namespace = str(row["namespace"])
        if namespace not in completions or int(row.get("idx", 0)) == 0:
            completions[namespace] = row

    eligible: list[Eligible] = []
    for namespace, item in metadata.items():
        if namespace not in completions or namespace not in prompts:
            continue
        dependencies = sorted(
            {
                str(dependency)
                for values in item["dependency"].values()
                for dependency in values
                if _eligible_dependency(str(dependency))
            }
        )
        for dependency in dependencies:
            eligible.append(
                Eligible(
                    benchmark="deveval",
                    native_id=namespace,
                    dependency=dependency,
                    cluster=str(item["project_path"]),
                    payload={
                        "item": item,
                        "prompt": prompts[namespace],
                        "completion": completions[namespace],
                    },
                )
            )
    selected = _select(eligible)
    cases: list[dict[str, Any]] = []
    gold: list[dict[str, Any]] = []
    for value in selected:
        item = value.payload["item"]
        prompt = value.payload["prompt"]
        completion = value.payload["completion"]
        function_name = str(prompt["function_name"])
        source = build_deveval_function(
            str(prompt["input_code"]),
            str(completion["completion"]),
            function_name,
        )
        label = "inc"
        reason = "candidate_function_unrecoverable"
        if source is not None:
            invoked = calls_dependency(source, value.dependency)
            if invoked is True:
                label, reason = "sup", "candidate_direct_call"
            elif invoked is False:
                label, reason = "cem", "complete_candidate_missing_direct_call"
        cid = case_id(value.benchmark, value.native_id, value.dependency)
        repo = cases_root / cid
        repo.mkdir(parents=True, exist_ok=True)
        (repo / "main.py").write_text(source or "# candidate function unavailable\n", encoding="utf-8")
        context = "\n\n".join(
            str(prompt.get(key) or "")
            for key in ("import_contexts", "contexts_above", "contexts_below")
        )
        (repo / "context.txt").write_text(context, encoding="utf-8")
        requirement = "\n".join(
            str(item["requirement"].get(key, "")) for key in ("Functionality", "Arguments")
        )
        (repo / "README.md").write_text(requirement + "\n", encoding="utf-8")
        cases.append(
            _case_row(
                cid=cid,
                benchmark=value.benchmark,
                native_id=value.native_id,
                cluster=value.cluster,
                dependency=value.dependency,
                repo=repo,
                pitch=requirement,
                readme=requirement,
                demo_anchor=function_name,
                project=str(item["project_path"]),
                split="local_infilling",
                protected=False,
                evidence_scope="callable",
            )
        )
        gold.append(
            _gold_row(
                cid,
                value,
                label,
                reason,
                source or "",
                native_success=None,
            )
        )
    return cases, gold, {
        "metadata_sha256": sha256_file(metadata_path),
        "prompt_sha256": sha256_file(prompt_path),
        "completion_sha256": sha256_file(completion_path),
        "metadata_rows": len(metadata),
        "completion_namespaces": len(completions),
        "eligible_atomic_claims": len(eligible),
        "selected": len(cases),
    }


def _prepare_appworld(
    bench: Path, cases_root: Path
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    vendor = bench / "vendor" / "AppWorld"
    data = vendor / "data"
    output = (
        vendor
        / "experiments"
        / "outputs"
        / "legacy_react_code_agent"
        / "openai"
        / "gpt-4o-2024-05-13"
        / "dev"
    )
    task_ids = [
        line.strip()
        for line in (data / "datasets" / "dev.txt").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    docs = _appworld_api_docs(data / "api_docs" / "standard")
    eligible: list[Eligible] = []
    for task_id in task_ids:
        task = data / "tasks" / task_id
        required_path = task / "ground_truth" / "required_apis.json"
        calls_path = output / "tasks" / task_id / "logs" / "api_calls.jsonl"
        interaction_path = output / "tasks" / task_id / "logs" / "environment_io.md"
        if not required_path.is_file() or not calls_path.is_file() or not interaction_path.is_file():
            continue
        for dependency in read_json(required_path):
            dependency = str(dependency)
            if _excluded_appworld_dependency(dependency):
                continue
            eligible.append(
                Eligible(
                    benchmark="appworld",
                    native_id=task_id,
                    dependency=dependency,
                    cluster=task_id.rsplit("_", 1)[0],
                    payload={
                        "task": task,
                        "calls_path": calls_path,
                        "interaction_path": interaction_path,
                        "output_task": output / "tasks" / task_id,
                        "docs": docs,
                    },
                )
            )
    selected = _select(eligible)
    cases: list[dict[str, Any]] = []
    gold: list[dict[str, Any]] = []
    for value in selected:
        payload = value.payload
        specs = read_json(payload["task"] / "specs.json")
        trace_source = extract_python_blocks(
            payload["interaction_path"].read_text(encoding="utf-8")
        )
        expected = payload["docs"].get(value.dependency)
        label, reason = "inc", "required_api_doc_missing_or_ambiguous"
        if expected is not None:
            calls = read_jsonl(payload["calls_path"])
            invoked = any(_matches_endpoint(row, expected) for row in calls)
            label = "sup" if invoked else "cem"
            reason = (
                "structured_trajectory_contains_required_api"
                if invoked
                else "complete_structured_trajectory_missing_required_api"
            )
        native_success = _appworld_native_success(
            payload["output_task"] / "evaluation" / "report.md"
        )
        cid = case_id(value.benchmark, value.native_id, value.dependency)
        repo = cases_root / cid
        repo.mkdir(parents=True, exist_ok=True)
        (repo / "main.py").write_text(trace_source or "# no Python interactions\n", encoding="utf-8")
        instruction = str(specs["instruction"])
        (repo / "README.md").write_text(instruction + "\n", encoding="utf-8")
        cases.append(
            _case_row(
                cid=cid,
                benchmark=value.benchmark,
                native_id=value.native_id,
                cluster=value.cluster,
                dependency=value.dependency,
                repo=repo,
                pitch=instruction,
                readme=instruction,
                demo_anchor="official AppWorld agent trajectory",
                project="AppWorld task",
                split="dev",
                protected=True,
                evidence_scope="module",
            )
        )
        gold.append(
            _gold_row(
                cid,
                value,
                label,
                reason,
                canonical_sha256(read_jsonl(payload["calls_path"])),
                native_success=native_success,
            )
        )
    metadata_path = output / "metadata.json"
    return cases, gold, {
        "data_version": (data / "version.txt").read_text(encoding="utf-8").strip(),
        "experiment_metadata_sha256": sha256_file(metadata_path),
        "dev_task_count": len(task_ids),
        "eligible_atomic_claims": len(eligible),
        "selected": len(cases),
        "protected_plaintext_in_public_manifest": False,
    }


def _select(values: list[Eligible]) -> list[Eligible]:
    ordered = sorted(
        values,
        key=lambda row: (
            selection_key(row.benchmark, row.native_id, row.dependency),
            row.native_id,
            row.dependency,
        ),
    )
    return ordered[:SAMPLE_SIZE]


def _case_row(
    *,
    cid: str,
    benchmark: str,
    native_id: str,
    cluster: str,
    dependency: str,
    repo: Path,
    pitch: str,
    readme: str,
    demo_anchor: str,
    project: str,
    split: str,
    protected: bool,
    evidence_scope: str,
) -> dict[str, Any]:
    claim = {
        "id": cid + "-c0",
        "type": "sdk",
        "dependency": dependency,
        "text": f"The candidate invokes {dependency} on the demonstrated path.",
        "demo_anchor": demo_anchor,
    }
    row = {
        "schema_version": "0xreviewer-external-label-free-input-v1",
        "protocol_id": PROTOCOL_ID,
        "case_id": cid,
        "benchmark": benchmark,
        "native_id": native_id,
        "cluster_id": opaque_id(f"{benchmark}|{cluster}"),
        "protected_source": protected,
        "repo_path": str(repo.resolve()),
        "repo_artifact_sha256": artifact_hash(repo),
        "submission": {
            "id": cid,
            "pitch": pitch,
            "readme": readme,
            "repo_path": str(repo.resolve()),
            "claims": [claim],
            "meta": {
                "source": benchmark,
                "project": project,
                "event": "external benchmark",
                "repo_status": "complete_candidate_artifact",
                "split": split,
                "entry_points": ["main.py"],
                "evidence_scope": evidence_scope,
            },
        },
        "claim": claim,
    }
    row["input_sha256"] = canonical_sha256(
        {
            key: value
            for key, value in row.items()
            if key not in {"repo_path", "submission", "input_sha256"}
        }
        | {
            "submission": {
                key: value
                for key, value in row["submission"].items()
                if key != "repo_path"
            }
        }
    )
    validate_label_free(row)
    return row


def _gold_row(
    cid: str,
    value: Eligible,
    label: str,
    reason: str,
    evidence: str,
    *,
    native_success: bool | None,
) -> dict[str, Any]:
    return {
        "schema_version": "0xreviewer-external-deterministic-gold-v1",
        "protocol_id": PROTOCOL_ID,
        "case_id": cid,
        "benchmark": value.benchmark,
        "cluster_id": opaque_id(f"{value.benchmark}|{value.cluster}"),
        "label": label,
        "reason_code": reason,
        "oracle_evidence_sha256": sha256_text(evidence),
        "native_success": native_success,
    }


def _public_input(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": "0xreviewer-external-public-input-manifest-v1",
        "protocol_id": row["protocol_id"],
        "case_id": row["case_id"],
        "benchmark": row["benchmark"],
        "native_item_sha256": opaque_id(f"{row['benchmark']}|{row['native_id']}"),
        "cluster_id": row["cluster_id"],
        "dependency_sha256": sha256_text(row["claim"]["dependency"]),
        "input_sha256": row["input_sha256"],
        "repo_artifact_sha256": row["repo_artifact_sha256"],
        "protected_source": row["protected_source"],
    }


def _eligible_dependency(value: str) -> bool:
    tail = dependency_aliases(value)[-1]
    return bool(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", tail)) and not tail.startswith("__")


def _excluded_appworld_dependency(value: str) -> bool:
    app, _, api = value.partition(".")
    return app in {"supervisor", "api_docs"} or api == "login"


def _appworld_api_docs(root: Path) -> dict[str, dict[str, str] | None]:
    output: dict[str, dict[str, str] | None] = {}
    for path in sorted(root.glob("*.json")):
        payload = read_json(path)
        for value in payload.values():
            if not isinstance(value, dict):
                continue
            name = f"{value.get('app_name')}.{value.get('api_name')}"
            record = {"method": str(value.get("method", "")).upper(), "path": str(value["path"])}
            if name in output and output[name] != record:
                output[name] = None
            else:
                output[name] = record
    return output


def _matches_endpoint(row: dict[str, Any], expected: dict[str, str]) -> bool:
    if str(row.get("method", "")).upper() != expected["method"]:
        return False
    actual_path = urlsplit(str(row.get("url", ""))).path.rstrip("/") or "/"
    template = expected["path"].rstrip("/") or "/"
    pattern = re.sub(r"\\\{[^{}]+\\\}", r"[^/]+", re.escape(template))
    return re.fullmatch(pattern, actual_path) is not None


def _appworld_native_success(path: Path) -> bool | None:
    if not path.is_file():
        return None
    text = path.read_text(encoding="utf-8")
    failed = re.search(r"Num Failed Tests\s*:\s*(\d+)", text)
    total = re.search(r"Num Total\s+Tests\s*:\s*(\d+)", text)
    if failed is None or total is None or int(total.group(1)) <= 0:
        return None
    return int(failed.group(1)) == 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="benchmark")
    args = parser.parse_args(argv)
    result = prepare(args.root)
    print(json.dumps({"status": "prepared", **result}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
