from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from benchmark.checker_common import (
    canonical_sha256,
    dependency_matches,
    prediction_row,
    read_jsonl,
    sha256_file,
    write_json,
    write_jsonl,
)


RUN_ID = "final-151-packaged-checkers-20260724-v1"
EXCLUDED_PARTS = {
    ".git",
    ".github",
    ".mypy_cache",
    ".pytest_cache",
    ".tox",
    ".venv",
    "__pycache__",
    "build",
    "dist",
    "docs",
    "examples",
    "generated",
    "node_modules",
    "site-packages",
    "tests",
    "test",
    "vendor",
    "venv",
}


def _run_git(repo: Path, args: list[str], *, text: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", "-c", f"safe.directory={repo.as_posix()}", "-C", str(repo), *args],
        capture_output=True,
        text=text,
        encoding="utf-8" if text else None,
        errors="replace" if text else None,
        timeout=60,
        check=False,
    )


def _repos_for(submission_id: str, roots: list[Path]) -> list[Path]:
    out: list[Path] = []
    for root in roots:
        base = root / submission_id
        if not base.is_dir():
            continue
        candidates = sorted(path for path in base.iterdir() if path.is_dir())
        if (base / ".git").exists():
            candidates.insert(0, base)
        for path in candidates:
            if (path / ".git").exists() and path not in out:
                out.append(path)
    return out


def _tokenise_dependency(value: str) -> set[str]:
    return {
        token.casefold()
        for token in re.findall(r"[A-Za-z][A-Za-z0-9_-]{2,}", value)
        if token.casefold() not in {"api", "sdk", "model", "contract"}
    }


def _select_python_blobs(
    repo: Path,
    dependency: str,
    *,
    max_files: int = 64,
    max_bytes: int = 4 * 1024 * 1024,
) -> tuple[list[tuple[str, bytes]], dict[str, Any]]:
    head = _run_git(repo, ["rev-parse", "HEAD"])
    if head.returncode != 0:
        return [], {"error": "head_unreadable"}
    listing = _run_git(repo, ["ls-tree", "-r", "-z", "--name-only", "HEAD"], text=False)
    if listing.returncode != 0:
        return [], {"error": "git_tree_unreadable", "head": head.stdout.strip()}
    paths = [
        raw.decode("utf-8", errors="replace")
        for raw in listing.stdout.split(b"\x00")
        if raw and raw.lower().endswith(b".py")
    ]
    paths = [
        path
        for path in paths
        if not (set(part.casefold() for part in Path(path).parts) & EXCLUDED_PARTS)
    ]
    tokens = _tokenise_dependency(dependency)

    def rank(path: str) -> tuple[int, str]:
        lowered = path.casefold()
        return (-sum(token in lowered for token in tokens), lowered)

    selected: list[tuple[str, bytes]] = []
    total = 0
    failures = 0
    for path in sorted(paths, key=rank):
        if len(selected) >= max_files:
            break
        blob = _run_git(repo, ["show", f"HEAD:{path}"], text=False)
        if blob.returncode != 0:
            failures += 1
            continue
        if total + len(blob.stdout) > max_bytes:
            continue
        try:
            blob.stdout.decode("utf-8")
        except UnicodeDecodeError:
            failures += 1
            continue
        selected.append((path, blob.stdout))
        total += len(blob.stdout)
    return selected, {
        "head": head.stdout.strip(),
        "python_blob_count": len(paths),
        "selected_file_count": len(selected),
        "selected_bytes": total,
        "blob_read_failures": failures,
    }


def _json_from_stdout(stdout: str) -> dict[str, Any]:
    for line in reversed(stdout.splitlines()):
        try:
            value = json.loads(line)
        except ValueError:
            continue
        if isinstance(value, dict):
            return value
    return {"ok": False, "error": "missing_json_output"}


def _scalpel_one(
    case: dict[str, Any],
    *,
    roots: list[Path],
    expected_pins: set[str],
    python: Path,
    driver: Path,
    timeout: float,
) -> dict[str, Any]:
    repos = _repos_for(str(case["case_id"]), roots)
    dependency = str(case["claim"]["dependency"])
    if not repos:
        return prediction_row(
            case=case,
            method="scalpel_callgraph",
            verdict="n/a",
            reason="exact_submission_repository_unavailable",
            receipt={"upstream_tool": "Scalpel", "repositories_found": 0},
        )
    all_blobs: list[tuple[str, str, bytes]] = []
    repo_receipts: list[dict[str, Any]] = []
    for repo_index, repo in enumerate(repos):
        blobs, receipt = _select_python_blobs(repo, dependency)
        receipt["repo_index"] = repo_index
        receipt["path_sha256"] = hashlib.sha256(str(repo).encode("utf-8")).hexdigest()
        receipt["pin_match"] = receipt.get("head") in expected_pins
        repo_receipts.append(receipt)
        if receipt["pin_match"]:
            all_blobs.extend((f"repo{repo_index}/{path}", path, data) for path, data in blobs)
    if not any(receipt.get("pin_match") for receipt in repo_receipts):
        return prediction_row(
            case=case,
            method="scalpel_callgraph",
            verdict="n/a",
            reason="repository_head_does_not_match_frozen_pin",
            receipt={"upstream_tool": "Scalpel", "repositories": repo_receipts},
        )
    if not all_blobs:
        return prediction_row(
            case=case,
            method="scalpel_callgraph",
            verdict="n/a",
            reason="no_selected_python_production_source",
            receipt={"upstream_tool": "Scalpel", "repositories": repo_receipts},
        )

    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="0xr-final151-scalpel-") as raw:
        root = Path(raw)
        sources: list[Path] = []
        for logical, _original, data in all_blobs:
            target = root.joinpath(*Path(logical).parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            sources.append(target)
        command = [str(python), str(driver), "--package-root", str(root)]
        for source in sources:
            command.extend(["--source", str(source)])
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
            output = _json_from_stdout(completed.stdout)
        except subprocess.TimeoutExpired as exc:
            completed = None
            output = {"ok": False, "error": "timeout", "stderr": exc.stderr or ""}
    graph = output.get("graph") if isinstance(output.get("graph"), dict) else {}
    callees = sorted({str(callee) for values in graph.values() for callee in values})
    matched = sorted(call for call in callees if dependency_matches(call, dependency))
    if completed is None or not output.get("ok"):
        verdict, reason = "inc", "scalpel_tool_failure"
    elif matched:
        verdict, reason = "part", "repository_call_edge_without_demonstrated_anchor"
    else:
        verdict, reason = "inc", "repository_wide_absence_cannot_establish_cem"
    return prediction_row(
        case=case,
        method="scalpel_callgraph",
        verdict=verdict,
        reason=reason,
        receipt={
            "upstream_tool": "Scalpel",
            "upstream_commit": "dd48ba0cb1d4b252439849856caee8d878b6206e",
            "python": str(python),
            "repositories": repo_receipts,
            "elapsed_seconds": round(time.monotonic() - started, 6),
            "returncode": completed.returncode if completed is not None else None,
            "graph_node_count": len(graph),
            "call_edge_count": sum(len(values) for values in graph.values()),
            "matched_calls": matched,
            "tool_error": output.get("error"),
        },
    )


def _run_dynapyt_canary(root: Path, out: Path, python: Path) -> str:
    source = "def dependency(value):\n    return value\n\ndef target():\n    return dependency(1)\n\ntarget()\n"
    with tempfile.TemporaryDirectory(prefix="0xr-dynapyt-canary-") as raw:
        entry = Path(raw) / "entry.py"
        entry.write_text(source, encoding="utf-8")
        completed = subprocess.run(
            [
                str(python),
                str(root / "tools" / "dynapyt_driver.py"),
                "--entry",
                str(entry),
                "--timeout",
                "20",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
            check=False,
        )
        payload = _json_from_stdout(completed.stdout)
    receipt = {
        "schema_version": "0xreviewer-dynapyt-canary-v1",
        "upstream_tool": "DynaPyt",
        "upstream_version": "4.1.0",
        "python": str(python),
        "source_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
        "adapter_returncode": completed.returncode,
        "tool_ok": bool(payload.get("ok")),
        "trace_complete": bool(payload.get("trace_complete")),
        "tool_returncode": payload.get("returncode"),
        "tool_error": payload.get("error"),
    }
    write_json(out / "canaries" / "dynapyt.json", receipt)
    return sha256_file(out / "canaries" / "dynapyt.json")


def run(args: argparse.Namespace) -> Path:
    root = Path(args.root).resolve()
    inputs = Path(args.inputs).resolve()
    pins_path = Path(args.repo_pins).resolve()
    cases_raw = read_jsonl(inputs)
    if len(cases_raw) != 151:
        raise ValueError("Final-151 checker run requires exactly 151 label-free rows")
    cases = [
        {
            **case,
            "case_id": str(case["id"]),
            "benchmark": "final151",
            "cluster_id": str(case["id"]),
            "input_sha256": canonical_sha256(case),
        }
        for case in cases_raw
    ]
    pins_by_id: dict[str, set[str]] = {}
    for row in read_jsonl(pins_path):
        pins_by_id.setdefault(str(row["submission_id"]), set()).add(str(row["commit_sha"]))
    cache_roots = [Path(value).resolve() for value in args.repo_cache]
    out = root / "results" / RUN_ID
    predictions = out / "predictions"
    predictions.mkdir(parents=True, exist_ok=True)
    dynapyt_canary_sha256 = _run_dynapyt_canary(
        root, out, Path(args.dynapyt_python).resolve()
    )

    static_rows: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:
        futures = {
            executor.submit(
                _scalpel_one,
                case,
                roots=cache_roots,
                expected_pins=pins_by_id.get(str(case["case_id"]), set()),
                python=Path(args.scalpel_python),
                driver=root / "tools" / "scalpel_driver.py",
                timeout=args.timeout,
            ): str(case["case_id"])
            for case in cases
        }
        for index, future in enumerate(as_completed(futures), start=1):
            row = future.result()
            static_rows[str(row["case_id"])] = row
            if index % 10 == 0:
                print(f"scalpel_callgraph: {index}/151", flush=True)
    ordered_static = [static_rows[str(case["case_id"])] for case in cases]
    write_jsonl(predictions / "scalpel_callgraph.jsonl", ordered_static)
    unavailable_reasons = {
        "exact_submission_repository_unavailable",
        "repository_head_does_not_match_frozen_pin",
    }
    unavailable_ids = sorted(
        str(row["case_id"]) for row in ordered_static if row["reason"] in unavailable_reasons
    )
    python_applicable = sum(
        row["reason"]
        not in {
            *unavailable_reasons,
            "no_selected_python_production_source",
        }
        for row in ordered_static
    )
    write_json(
        out / "repository_static_coverage.json",
        {
            "schema_version": "0xreviewer-final151-checker-static-coverage-v1",
            "submission_count": 151,
            "exact_static_snapshot_available": 151 - len(unavailable_ids),
            "exact_static_snapshot_unavailable": len(unavailable_ids),
            "unavailable_submission_ids": unavailable_ids,
            "python_checker_applicable": python_applicable,
            "path_conflict_policy": "read exact Git objects; do not classify NTFS projection conflicts as repository absence",
            "ground_truth_loaded": False,
        },
    )

    canned: dict[str, list[dict[str, Any]]] = {
        "official_native_control": [],
        "dynapyt_callgraph": [],
        "r2e_equivalence": [],
    }
    for case in cases:
        canned["official_native_control"].append(
            prediction_row(
                case=case,
                method="official_native_control",
                verdict="n/a",
                reason="final151_has_no_benchmark_native_checker",
                receipt={"control_kind": "not_applicable"},
            )
        )
        canned["dynapyt_callgraph"].append(
            prediction_row(
                case=case,
                method="dynapyt_callgraph",
                verdict="n/a",
                reason="no_reproducible_demonstrated_python_entry_path",
                receipt={
                    "upstream_tool": "DynaPyt",
                    "upstream_version": "4.1.0",
                    "demo_anchor": case["claim"].get("demo_anchor"),
                    "tool_canary_sha256": dynapyt_canary_sha256,
                },
            )
        )
        canned["r2e_equivalence"].append(
            prediction_row(
                case=case,
                method="r2e_equivalence",
                verdict="n/a",
                reason="no_reference_implementation_for_functional_equivalence",
                receipt={
                    "upstream_tool": "R2E",
                    "upstream_commit": "bcbed156711bb939de14aa46b27eee15073f5272",
                    "axis": "functional_equivalence_only",
                    "cem_mapping": None,
                },
            )
        )
    for method, rows in canned.items():
        write_jsonl(predictions / f"{method}.jsonl", rows)
    print("scalpel_callgraph:", dict(sorted(Counter(row["verdict"] for row in ordered_static).items())))

    files = {path.stem: sha256_file(path) for path in sorted(predictions.glob("*.jsonl"))}
    manifest = {
        "schema_version": "0xreviewer-final151-checker-run-manifest-v1",
        "run_id": RUN_ID,
        "protocol_sha256": sha256_file(root / "final151_checker_protocol.json"),
        "label_free_inputs_sha256": sha256_file(inputs),
        "repo_pins_sha256": sha256_file(pins_path),
        "prediction_files": files,
        "row_count_per_method": 151,
        "gold_loaded": False,
        "cache_roots": [hashlib.sha256(str(value).encode("utf-8")).hexdigest() for value in cache_roots],
        "drivers": {
            "scalpel": sha256_file(root / "tools" / "scalpel_driver.py"),
            "dynapyt": sha256_file(root / "tools" / "dynapyt_driver.py"),
        },
        "dynapyt_canary_sha256": dynapyt_canary_sha256,
        "runner_sha256": sha256_file(Path(__file__)),
    }
    manifest["seal_sha256"] = canonical_sha256(manifest)
    write_json(out / "run_manifest.json", manifest)
    return out


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    benchmark_root = Path(__file__).resolve().parent
    repo_root = benchmark_root.parent
    parser.add_argument("--root", default=str(benchmark_root))
    parser.add_argument(
        "--inputs",
        default=os.getenv("FINAL151_PREDICTION_RECORDS"),
    )
    parser.add_argument(
        "--repo-pins",
        default=str(
            repo_root
            / "data"
            / "frozen"
            / "final-eval-v2"
            / "submission-time-pins"
            / "repo_pins_v1.jsonl"
        ),
    )
    parser.add_argument(
        "--repo-cache",
        action="append",
        default=[
            str(repo_root / ".cache" / "final151-checkers"),
            str(repo_root / ".cache" / "final151-checkers-cs"),
        ],
    )
    parser.add_argument("--scalpel-python", default=os.getenv("SCALPEL_PYTHON"))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--timeout", type=float, default=45.0)
    parser.add_argument(
        "--dynapyt-python",
        default=os.getenv("DYNAPYT_PYTHON", sys.executable),
    )
    return parser


if __name__ == "__main__":
    parser = _parser()
    parsed = parser.parse_args()
    if not parsed.inputs:
        parser.error("--inputs or FINAL151_PREDICTION_RECORDS is required")
    if not parsed.scalpel_python:
        parser.error("--scalpel-python or SCALPEL_PYTHON is required")
    print(run(parsed))
