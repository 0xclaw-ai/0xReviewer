from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from benchmark.checker_common import (
    canonical_sha256,
    prediction_row,
    read_jsonl,
    sha256_file,
    write_json,
    write_jsonl,
)


IMAGE = (
    "0xreviewer-r2e-repoexec@sha256:"
    "d35e5d68bd0362dd50ce4fbfab3060f1896d10b1294571451bd0a8276cc3cffa"
)
RUN_ID = "external-cem-3bench-v3-packaged-checkers"


def _prompt_constants(path: Path) -> dict[str, str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out: dict[str, str] = {}
    for node in tree.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if not isinstance(target, ast.Name):
            continue
        try:
            value = ast.literal_eval(node.value)
        except (ValueError, TypeError):
            if isinstance(node.value, ast.JoinedStr) and all(
                isinstance(part, ast.Constant) and isinstance(part.value, str)
                for part in node.value.values
            ):
                value = "".join(part.value for part in node.value.values)
            else:
                continue
        if isinstance(value, str):
            out[target.id] = value
    return out


def _extract_codeblock(output: str) -> str:
    # Exact behavior of upstream r2e.generators.testgen.utils.extract_codeblock.
    lines = output.split("\n")
    indices = [index for index, line in enumerate(lines) if "```" in line]
    if len(indices) < 2:
        return ""
    return "\n".join(lines[indices[0] + 1 : indices[1]])


def _module_source(item: dict[str, Any], candidate: str) -> str | None:
    entry = str(item["entry_point"])
    solution = str(item["solution"])
    renamed, count = re.subn(
        rf"(?m)^((?:async\s+)?def\s+){re.escape(entry)}(\s*\()",
        rf"\1reference_{entry}\2",
        solution,
        count=1,
    )
    if count != 1:
        return None
    source_module = str(item["module"])
    prefix = (
        "import importlib as _importlib\n"
        f"_upstream = _importlib.import_module({source_module!r})\n"
        "for _key, _value in vars(_upstream).items():\n"
        "    if _key not in {'__name__', '__package__', '__spec__', '__loader__', "
        "'__file__', '__cached__', '__builtins__'}:\n"
        "        globals()[_key] = _value\n"
        "del _key, _value\n"
    )
    module = prefix + "\n" + renamed.strip() + "\n\n" + candidate.strip() + "\n"
    try:
        ast.parse(module)
    except SyntaxError:
        return None
    return module


def _docker_execute(case_dir: Path, project: str, timeout: float) -> dict[str, Any]:
    command = [
        "docker",
        "run",
        "--rm",
        "--network",
        "none",
        "--memory",
        "512m",
        "--cpus",
        "1",
        "--pids-limit",
        "128",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges",
        "--read-only",
        "--tmpfs",
        "/tmp:rw,noexec,nosuid,size=64m",
        "--mount",
        f"type=bind,source={case_dir},target=/work,readonly",
        "--workdir",
        "/work",
        "--env",
        f"PYTHONPATH=/opt/repoexec/{project}",
        IMAGE,
        "python",
        "-m",
        "unittest",
        "-q",
        "test_equiv.py",
    ]
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        return {
            "status": "execution_timeout",
            "returncode": None,
            "stdout_sha256": hashlib.sha256((exc.stdout or "").encode("utf-8")).hexdigest(),
            "stderr_sha256": hashlib.sha256((exc.stderr or "").encode("utf-8")).hexdigest(),
        }
    stderr = completed.stderr
    if completed.returncode == 0:
        status = "equivalent"
    elif "AssertionError" in stderr or "FAILED (failures=" in stderr:
        status = "non_equivalent"
    else:
        status = "execution_error"
    return {
        "status": status,
        "returncode": completed.returncode,
        "stdout_sha256": hashlib.sha256(completed.stdout.encode("utf-8")).hexdigest(),
        "stderr_sha256": hashlib.sha256(stderr.encode("utf-8")).hexdigest(),
        "stderr_tail": stderr[-1000:] if status == "execution_error" else None,
    }


def run(args: argparse.Namespace) -> Path:
    root = Path(args.root).resolve()
    data_root = Path(args.data_root).resolve()
    run_root = root / "results" / RUN_ID
    private_inputs = data_root / "work" / "private_inputs.jsonl"
    if sha256_file(private_inputs) != "4b1dba36b923f4b66803341e49a6b2c98cc69932037630be7443c3dbc987404c":
        raise ValueError("external input hash changed")
    rows = read_jsonl(private_inputs)
    repoexec_rows = [row for row in rows if row["benchmark"] == "repoexec"]
    if len(repoexec_rows) != 48:
        raise ValueError("expected 48 frozen RepoExec cases")

    from datasets import Dataset
    from dotenv import load_dotenv
    from openai import OpenAI

    load_dotenv(Path(args.env_file).resolve())
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        raise ValueError("DEEPSEEK_API_KEY is required")
    client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")
    dataset = Dataset.from_file(args.repoexec_arrow)
    upstream = root / "vendor" / "R2E"
    prompt_path = upstream / "src" / "r2e" / "generators" / "testgen" / "prompt.py"
    parser_path = upstream / "src" / "r2e" / "generators" / "testgen" / "utils.py"
    prompts = _prompt_constants(prompt_path)
    system = prompts["SYSTEM_MESSAGE"]
    task_template = prompts["TASK_MESSAGE_FUNCTION"]
    tests_root = run_root / "receipts" / "r2e_tests"
    tests_root.mkdir(parents=True, exist_ok=True)
    receipt_lock = threading.Lock()
    provider_receipts: list[dict[str, Any]] = []

    def one(case: dict[str, Any]) -> dict[str, Any]:
        started = time.monotonic()
        item = dict(dataset[int(case["native_id"])])
        entry = str(item["entry_point"])
        candidate = (Path(case["repo_path"]) / "main.py").read_text(
            encoding="utf-8", errors="replace"
        )
        module = _module_source(item, candidate)
        if module is None:
            functional = {
                "status": "module_construction_error",
                "returncode": None,
            }
            test = ""
            response_hash = None
            provider = {
                "case_id": case["case_id"],
                "status": "not_called_module_construction_error",
            }
        else:
            reference_context = (str(item["prompt"]) + "\n" + str(item["solution"]))[-24000:]
            messages = [
                {"role": "system", "content": system},
                {"role": "user", "content": reference_context},
                {
                    "role": "user",
                    "content": task_template.format(function_name=entry),
                },
            ]
            prompt_hash = canonical_sha256(messages)
            call_started = time.monotonic()
            try:
                response = client.chat.completions.create(
                    model="deepseek-chat",
                    messages=messages,
                    temperature=0.0,
                    max_tokens=2048,
                    timeout=60,
                )
                raw = response.choices[0].message.content or ""
                response_hash = hashlib.sha256(raw.encode("utf-8")).hexdigest()
                test = _extract_codeblock(raw)
                provider = {
                    "case_id": case["case_id"],
                    "status": "completed",
                    "requested_model": "deepseek-chat",
                    "response_model": response.model,
                    "prompt_sha256": prompt_hash,
                    "response_sha256": response_hash,
                    "elapsed_seconds": round(time.monotonic() - call_started, 6),
                    "usage": {
                        "prompt_tokens": getattr(response.usage, "prompt_tokens", None),
                        "completion_tokens": getattr(response.usage, "completion_tokens", None),
                        "total_tokens": getattr(response.usage, "total_tokens", None),
                    },
                }
            except Exception as exc:
                test = ""
                response_hash = None
                provider = {
                    "case_id": case["case_id"],
                    "status": "provider_error",
                    "requested_model": "deepseek-chat",
                    "prompt_sha256": prompt_hash,
                    "error_type": type(exc).__name__,
                    "elapsed_seconds": round(time.monotonic() - call_started, 6),
                }
            if not test:
                functional = {
                    "status": (
                        "provider_error"
                        if provider["status"] == "provider_error"
                        else "test_parse_error"
                    ),
                    "returncode": None,
                }
            else:
                case_test_dir = tests_root / str(case["case_id"])
                case_test_dir.mkdir(parents=True, exist_ok=True)
                (case_test_dir / "fut_module.py").write_text(module, encoding="utf-8")
                (case_test_dir / "test_equiv.py").write_text(test + "\n", encoding="utf-8")
                functional = _docker_execute(
                    case_test_dir, str(item["project"]), args.execution_timeout
                )
        with receipt_lock:
            provider_receipts.append(provider)
        return prediction_row(
            case=case,
            method="r2e_equivalence",
            verdict="n/a",
            reason="functional_equivalence_is_not_a_cem_verdict",
            receipt={
                "upstream_tool": "R2E",
                "upstream_commit": "bcbed156711bb939de14aa46b27eee15073f5272",
                "axis": "functional_equivalence_only",
                "functional_status": functional["status"],
                "container_returncode": functional.get("returncode"),
                "container_stdout_sha256": functional.get("stdout_sha256"),
                "container_stderr_sha256": functional.get("stderr_sha256"),
                "container_error_tail": functional.get("stderr_tail"),
                "generated_test_sha256": (
                    hashlib.sha256(test.encode("utf-8")).hexdigest() if test else None
                ),
                "response_sha256": response_hash,
                "elapsed_seconds": round(time.monotonic() - started, 6),
                "cem_mapping": None,
            },
        )

    completed: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(one, row): str(row["case_id"]) for row in repoexec_rows}
        for index, future in enumerate(as_completed(futures), start=1):
            row = future.result()
            completed[str(row["case_id"])] = row
            if index % 4 == 0:
                print(f"r2e RepoExec: {index}/48", flush=True)

    final_rows: list[dict[str, Any]] = []
    for case in rows:
        case_id = str(case["case_id"])
        if case_id in completed:
            final_rows.append(completed[case_id])
            continue
        reason = (
            "deveval_official_source_and_dependency_bundles_unavailable"
            if case["benchmark"] == "deveval"
            else "r2e_not_applicable_to_stateful_appworld_trajectory"
        )
        final_rows.append(
            prediction_row(
                case=case,
                method="r2e_equivalence",
                verdict="n/a",
                reason=reason,
                receipt={
                    "upstream_tool": "R2E",
                    "upstream_commit": "bcbed156711bb939de14aa46b27eee15073f5272",
                    "axis": "functional_equivalence_only",
                    "functional_status": "not_applicable",
                    "cem_mapping": None,
                },
            )
        )
    prediction_path = run_root / "predictions" / "r2e_equivalence.jsonl"
    write_jsonl(prediction_path, final_rows)
    write_jsonl(
        run_root / "receipts" / "r2e_provider.jsonl",
        sorted(provider_receipts, key=lambda row: str(row["case_id"])),
    )

    manifest_path = run_root / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["prediction_files"]["r2e_equivalence"] = sha256_file(prediction_path)
    manifest["r2e"] = {
        "protocol_sha256": sha256_file(root / "r2e_external_protocol.json"),
        "prompt_sha256": sha256_file(prompt_path),
        "test_parser_sha256": sha256_file(parser_path),
        "provider_receipts_sha256": sha256_file(
            run_root / "receipts" / "r2e_provider.jsonl"
        ),
        "generated_test_cases": sum(
            row["receipt"]["generated_test_sha256"] is not None
            for row in final_rows
            if row["benchmark"] == "repoexec"
        ),
        "image": IMAGE,
        "ground_truth_loaded": False,
        "runner_sha256": sha256_file(Path(__file__)),
    }
    manifest.pop("seal_sha256", None)
    manifest["seal_sha256"] = canonical_sha256(manifest)
    write_json(manifest_path, manifest)
    return run_root


def reexecute(args: argparse.Namespace) -> Path:
    """Reuse frozen generated tests after correcting only the executable environment."""
    root = Path(args.root).resolve()
    data_root = Path(args.data_root).resolve()
    run_root = root / "results" / RUN_ID
    inputs = read_jsonl(data_root / "work" / "private_inputs.jsonl")
    by_id = {str(row["case_id"]): row for row in inputs}
    from datasets import Dataset

    dataset = Dataset.from_file(args.repoexec_arrow)
    prediction_path = run_root / "predictions" / "r2e_equivalence.jsonl"
    existing = read_jsonl(prediction_path)
    tests_root = run_root / "receipts" / "r2e_tests"
    corrected: list[dict[str, Any]] = []
    for index, row in enumerate(existing, start=1):
        if row["benchmark"] != "repoexec":
            corrected.append(row)
            continue
        case = by_id[str(row["case_id"])]
        item = dict(dataset[int(case["native_id"])])
        test_dir = tests_root / str(row["case_id"])
        test_path = test_dir / "test_equiv.py"
        if not test_path.is_file():
            corrected.append(row)
            continue
        frozen_test = test_path.read_text(encoding="utf-8")
        if frozen_test.endswith("\n"):
            frozen_test = frozen_test[:-1]
        frozen_test_hash = hashlib.sha256(frozen_test.encode("utf-8")).hexdigest()
        candidate = (Path(case["repo_path"]) / "main.py").read_text(
            encoding="utf-8", errors="replace"
        )
        module = _module_source(item, candidate)
        if module is None:
            functional = {"status": "module_construction_error", "returncode": None}
        else:
            (test_dir / "fut_module.py").write_text(module, encoding="utf-8")
            functional = _docker_execute(
                test_dir, str(item["project"]), args.execution_timeout
            )
        receipt = dict(row["receipt"])
        if receipt.get("generated_test_sha256") != frozen_test_hash:
            raise ValueError(f"generated R2E test changed: {row['case_id']}")
        receipt.update(
            {
                "functional_status": functional["status"],
                "container_returncode": functional.get("returncode"),
                "container_stdout_sha256": functional.get("stdout_sha256"),
                "container_stderr_sha256": functional.get("stderr_sha256"),
                "container_error_tail": functional.get("stderr_tail"),
                "execution_image": IMAGE,
                "environment_amendment": "r2e-repoexec-full-source-environment-20260724-v1",
                "new_model_calls_for_environment_correction": 0,
            }
        )
        corrected.append({**row, "receipt": receipt})
        if index % 4 == 0:
            print(f"r2e corrected execution: {index}/144", flush=True)
    write_jsonl(prediction_path, corrected)
    manifest_path = run_root / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["prediction_files"]["r2e_equivalence"] = sha256_file(prediction_path)
    manifest["r2e"].update(
        {
            "image": IMAGE,
            "environment_amendment_sha256": sha256_file(
                root / "r2e_environment_amendment.json"
            ),
            "dockerfile_sha256": sha256_file(
                root / "docker" / "R2ERepoExec.Dockerfile"
            ),
            "environment_correction_new_model_calls": 0,
            "runner_sha256": sha256_file(Path(__file__)),
        }
    )
    manifest.pop("seal_sha256", None)
    manifest["seal_sha256"] = canonical_sha256(manifest)
    write_json(manifest_path, manifest)
    return run_root


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    benchmark_root = Path(__file__).resolve().parent
    parser.add_argument("--root", default=str(benchmark_root))
    parser.add_argument("--data-root", default=str(benchmark_root))
    parser.add_argument(
        "--repoexec-arrow",
        default=os.getenv("REPOEXEC_ARROW"),
    )
    parser.add_argument("--env-file", default=".env")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--execution-timeout", type=float, default=30.0)
    parser.add_argument("--reexecute-frozen-tests", action="store_true")
    return parser


if __name__ == "__main__":
    parser = _parser()
    parsed = parser.parse_args()
    if not parsed.repoexec_arrow:
        parser.error("--repoexec-arrow or REPOEXEC_ARROW is required")
    print(reexecute(parsed) if parsed.reexecute_frozen_tests else run(parsed))
