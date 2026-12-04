from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

from benchmark.checker_common import (
    canonical_sha256,
    dependency_matches,
    prediction_row,
    python_calls,
    read_jsonl,
    sha256_file,
    synthesise_analysis_source,
    write_json,
    write_jsonl,
)


RUN_ID = "external-cem-3bench-v3-packaged-checkers"
METHODS = (
    "official_native_control",
    "scalpel_callgraph",
    "dynapyt_callgraph",
    "r2e_equivalence",
)


def _json_from_stdout(stdout: str) -> dict[str, Any]:
    for line in reversed(stdout.splitlines()):
        try:
            value = json.loads(line)
        except ValueError:
            continue
        if isinstance(value, dict):
            return value
    return {"ok": False, "error": "missing_json_output"}


def _identifier_names(source: str) -> tuple[set[str], bool]:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return set(), False
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.Attribute):
            names.add(node.attr)
    return names, True


def _official_native(case: dict[str, Any], case_dir: Path) -> dict[str, Any]:
    benchmark = str(case["benchmark"])
    source = (case_dir / "main.py").read_text(encoding="utf-8", errors="replace")
    dependency = str(case["claim"]["dependency"])
    if benchmark == "repoexec":
        names, parsed = _identifier_names(source)
        leaf = dependency.rsplit(".", 1)[-1]
        if not parsed:
            verdict, reason = "inc", "repoexec_identifier_parser_failed"
        else:
            verdict = "sup" if leaf in names else "cem"
            reason = "repoexec_dir_identifier_present" if verdict == "sup" else "repoexec_dir_identifier_absent"
        receipt = {
            "control_kind": "oracle_aligned_native_mechanism",
            "upstream_metric": "RepoExec DIR",
            "candidate_identifier_count": len(names),
            "dependency_leaf": leaf,
            "parser_complete": parsed,
        }
    elif benchmark == "deveval":
        verdict, reason = "n/a", "deveval_source_and_dependency_bundles_not_materialized"
        receipt = {
            "control_kind": "official_native_unavailable",
            "required_artifacts": ["Source_Code", "Dependency_Data"],
            "upstream_metric": "DevEval Recall@1",
        }
    elif benchmark == "appworld":
        calls, parsed = python_calls(source)
        matched = sorted(call for call in calls if dependency_matches(call, dependency))
        if not parsed:
            verdict, reason = "inc", "appworld_structured_trajectory_unparseable"
        else:
            verdict = "sup" if matched else "cem"
            reason = "appworld_structured_api_call_present" if matched else "appworld_structured_api_call_absent"
        receipt = {
            "control_kind": "oracle_aligned_native_consistency",
            "upstream_metric": "AppWorld structured API-call evaluator",
            "trajectory_complete_by_parent_protocol": True,
            "matched_calls": matched,
        }
    else:
        raise ValueError(f"unsupported external benchmark: {benchmark}")
    return prediction_row(
        case=case,
        method="official_native_control",
        verdict=verdict,
        reason=reason,
        receipt=receipt,
    )


def _scalpel(
    case: dict[str, Any],
    case_dir: Path,
    *,
    python: Path,
    driver: Path,
    timeout: float,
) -> dict[str, Any]:
    dependency = str(case["claim"]["dependency"])
    anchor = str(case["claim"]["demo_anchor"])
    source = synthesise_analysis_source(case_dir, anchor)
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="0xr-scalpel-") as raw:
        root = Path(raw)
        analysis_file = root / "analysis.py"
        analysis_file.write_text(source, encoding="utf-8")
        command = [
            str(python),
            str(driver),
            "--source",
            str(analysis_file),
            "--package-root",
            str(root),
        ]
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
        output = _json_from_stdout(completed.stdout)
    graph = output.get("graph") if isinstance(output.get("graph"), dict) else {}
    anchor_suffix = "." + anchor
    if str(case["benchmark"]) == "appworld":
        anchor_nodes = sorted(node for node in graph if node in {"analysis", "main"})
    else:
        anchor_nodes = sorted(node for node in graph if node == anchor or node.endswith(anchor_suffix))
    callees = sorted({callee for node in anchor_nodes for callee in graph.get(node, [])})
    matched = sorted(call for call in callees if dependency_matches(call, dependency))
    if completed.returncode != 0 or not output.get("ok"):
        verdict, reason = "inc", "scalpel_tool_failure"
    elif not anchor_nodes:
        verdict, reason = "inc", "scalpel_target_not_bound"
    elif matched:
        verdict, reason = "sup", "scalpel_target_callgraph_edge"
    else:
        verdict, reason = "cem", "scalpel_complete_external_candidate_missing_edge"
    receipt = {
        "upstream_tool": "Scalpel",
        "upstream_commit": "dd48ba0cb1d4b252439849856caee8d878b6206e",
        "python": str(python),
        "returncode": completed.returncode,
        "elapsed_seconds": round(time.monotonic() - started, 6),
        "analysis_source_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
        "anchor_nodes": anchor_nodes,
        "callees": callees,
        "matched_calls": matched,
        "stderr_sha256": hashlib.sha256(completed.stderr.encode("utf-8")).hexdigest(),
        "tool_error": output.get("error"),
    }
    return prediction_row(
        case=case,
        method="scalpel_callgraph",
        verdict=verdict,
        reason=reason,
        receipt=receipt,
    )


def _dynapyt(
    case: dict[str, Any],
    case_dir: Path,
    *,
    python: Path,
    driver: Path,
    timeout: float,
) -> dict[str, Any]:
    dependency = str(case["claim"]["dependency"])
    anchor = str(case["claim"]["demo_anchor"])
    source = synthesise_analysis_source(case_dir, anchor)
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="0xr-dynapyt-") as raw:
        root = Path(raw)
        entry = root / "entry.py"
        entry.write_text(source, encoding="utf-8")
        completed = subprocess.run(
            [str(python), str(driver), "--entry", str(entry), "--timeout", str(timeout)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout + 10,
            check=False,
        )
        output = _json_from_stdout(completed.stdout)
    graph_text = json.dumps(output.get("graph"), ensure_ascii=False, sort_keys=True)
    observed = dependency.casefold() in graph_text.casefold()
    trace_complete = bool(output.get("trace_complete"))
    if completed.returncode != 0:
        verdict, reason = "inc", "dynapyt_adapter_failure"
    elif observed:
        verdict, reason = "sup", "dynapyt_observed_dependency_call"
    elif trace_complete:
        # Merely importing a function definition is not coverage of its demonstrated path.
        verdict, reason = "inc", "dynapyt_trace_complete_but_target_path_uncovered"
    else:
        verdict, reason = "inc", "dynapyt_execution_incomplete"
    receipt = {
        "upstream_tool": "DynaPyt",
        "upstream_version": "4.1.0",
        "python": str(python),
        "returncode": completed.returncode,
        "elapsed_seconds": round(time.monotonic() - started, 6),
        "analysis_source_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
        "trace_complete": trace_complete,
        "target_path_covered": False,
        "observed_dependency": observed,
        "tool_returncode": output.get("returncode"),
        "tool_stderr_sha256": hashlib.sha256(str(output.get("stderr", "")).encode("utf-8")).hexdigest(),
        "tool_error": output.get("error"),
    }
    return prediction_row(
        case=case,
        method="dynapyt_callgraph",
        verdict=verdict,
        reason=reason,
        receipt=receipt,
    )


def _r2e_unavailable(case: dict[str, Any]) -> dict[str, Any]:
    benchmark = str(case["benchmark"])
    reason = (
        "r2e_reference_or_executable_repository_unavailable"
        if benchmark in {"repoexec", "deveval"}
        else "r2e_not_applicable_to_stateful_appworld_trajectory"
    )
    return prediction_row(
        case=case,
        method="r2e_equivalence",
        verdict="n/a",
        reason=reason,
        receipt={
            "upstream_tool": "R2E",
            "upstream_commit": "bcbed156711bb939de14aa46b27eee15073f5272",
            "axis": "functional_equivalence_only",
            "cem_mapping": None,
            "functional_status": "not_run",
        },
    )


def run(args: argparse.Namespace) -> Path:
    code_root = Path(args.root).resolve()
    data_root = Path(args.data_root).resolve()
    protocol = code_root / "checker_baseline_protocol.json"
    private_inputs = data_root / "work" / "private_inputs.jsonl"
    if sha256_file(private_inputs) != "4b1dba36b923f4b66803341e49a6b2c98cc69932037630be7443c3dbc987404c":
        raise ValueError("external private input hash differs from frozen protocol")
    cases = read_jsonl(private_inputs)
    if len(cases) != 144:
        raise ValueError("external checker run requires exactly 144 frozen cases")
    selected = tuple(args.methods or METHODS)
    unknown = sorted(set(selected) - set(METHODS))
    if unknown:
        raise ValueError(f"unknown methods: {unknown}")
    if "scalpel_callgraph" in selected and not args.scalpel_python:
        raise ValueError("Scalpel requires --scalpel-python or SCALPEL_PYTHON")

    result_root = code_root / "results" / RUN_ID
    prediction_root = result_root / "predictions"
    prediction_root.mkdir(parents=True, exist_ok=True)
    scalpel_driver = code_root / "tools" / "scalpel_driver.py"
    dynapyt_driver = code_root / "tools" / "dynapyt_driver.py"
    for method in selected:
        rows: list[dict[str, Any]] = []
        for index, case in enumerate(cases, start=1):
            case_dir = Path(case["repo_path"])
            if method == "official_native_control":
                row = _official_native(case, case_dir)
            elif method == "scalpel_callgraph":
                row = _scalpel(
                    case,
                    case_dir,
                    python=Path(args.scalpel_python),
                    driver=scalpel_driver,
                    timeout=args.timeout,
                )
            elif method == "dynapyt_callgraph":
                row = _dynapyt(
                    case,
                    case_dir,
                    python=Path(args.dynapyt_python),
                    driver=dynapyt_driver,
                    timeout=args.timeout,
                )
            else:
                row = _r2e_unavailable(case)
            rows.append(row)
            if index % 12 == 0:
                print(f"{method}: {index}/144", flush=True)
        path = prediction_root / f"{method}.jsonl"
        write_jsonl(path, rows)
        print(f"{method}: {dict(sorted(Counter(row['verdict'] for row in rows).items()))}")

    prediction_files = {
        path.stem: sha256_file(path) for path in sorted(prediction_root.glob("*.jsonl"))
    }
    manifest = {
        "schema_version": "0xreviewer-packaged-checker-run-manifest-v1",
        "run_id": RUN_ID,
        "protocol_sha256": sha256_file(protocol),
        "private_inputs_sha256": sha256_file(private_inputs),
        "methods": sorted(prediction_files),
        "prediction_files": prediction_files,
        "row_count_per_method": 144,
        "gold_loaded": False,
        "interpreters": {
            "scalpel": (
                str(Path(args.scalpel_python).resolve())
                if args.scalpel_python
                else None
            ),
            "dynapyt": str(Path(args.dynapyt_python).resolve()),
            "r2e": str(Path(args.r2e_python).resolve()) if args.r2e_python else None,
        },
        "drivers": {
            "scalpel": sha256_file(scalpel_driver),
            "dynapyt": sha256_file(dynapyt_driver),
        },
        "runner_sha256": sha256_file(Path(__file__)),
    }
    previous_manifest_path = result_root / "run_manifest.json"
    if previous_manifest_path.is_file():
        previous = json.loads(previous_manifest_path.read_text(encoding="utf-8"))
        if "r2e" in previous:
            manifest["r2e"] = previous["r2e"]
    manifest["seal_sha256"] = canonical_sha256(manifest)
    write_json(result_root / "run_manifest.json", manifest)
    return result_root


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(Path(__file__).resolve().parent))
    parser.add_argument("--data-root", default=str(Path(__file__).resolve().parent))
    parser.add_argument("--methods", nargs="*", choices=METHODS)
    parser.add_argument("--scalpel-python", default=os.getenv("SCALPEL_PYTHON"))
    parser.add_argument(
        "--dynapyt-python",
        default=os.getenv("DYNAPYT_PYTHON", sys.executable),
    )
    parser.add_argument("--r2e-python", default=os.getenv("R2E_PYTHON"))
    parser.add_argument("--timeout", type=float, default=20.0)
    return parser


if __name__ == "__main__":
    print(run(_parser().parse_args()))
