"""Package upstream native metrics without changing the sealed CEM benchmark."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
from typing import Any


RUN_ID = "external-native-metrics-v1"


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    encoded = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def dependency_recall(
    generated: dict[str, list[str]] | None,
    reference: dict[str, list[str]],
) -> float:
    expected = {
        item
        for values in reference.values()
        for item in values
    }
    if not expected:
        raise ValueError("standalone rows are outside DevEval Recall@k")
    if generated is None:
        return 0.0
    observed = {
        item
        for values in generated.values()
        for item in values
    }
    return len(expected & observed) / len(expected)


def score_deveval(
    *,
    completion_path: str | Path,
    log_path: str | Path,
    data_path: str | Path,
    ks: tuple[int, ...],
) -> dict[str, Any]:
    max_k = max(ks)
    output_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in read_jsonl(completion_path):
        namespace = str(row["namespace"])
        if len(output_groups[namespace]) < max_k:
            output_groups[namespace].append(row)

    metadata = {
        str(row["namespace"]): row
        for row in read_jsonl(data_path)
    }
    parsed: dict[str, dict[str, dict[str, list[str]] | None]] = defaultdict(dict)
    log_rows = read_jsonl(log_path)
    for row in log_rows:
        parsed[str(row["namespace"])][str(row["completion"])] = row[
            "generated_dependency"
        ]

    expected_namespaces = {
        namespace
        for namespace, rows in output_groups.items()
        if namespace in metadata
        and any(
            metadata[namespace]["dependency"].get(kind)
            for kind in ("intra_class", "intra_file", "cross_file")
        )
        and rows
    }
    if set(parsed) != expected_namespaces:
        missing = sorted(expected_namespaces - set(parsed))
        unexpected = sorted(set(parsed) - expected_namespaces)
        raise ValueError(
            "incomplete or unexpected DevEval official log: "
            f"missing={missing[:3]}, unexpected={unexpected[:3]}"
        )

    per_namespace: dict[str, list[float]] = {}
    for namespace, outputs in output_groups.items():
        if namespace not in parsed or namespace not in metadata:
            continue
        if len(outputs) != max_k:
            raise ValueError(f"{namespace}: expected {max_k} released completions")
        reference = metadata[namespace]["dependency"]
        scores = [
            dependency_recall(
                parsed[namespace][str(output["completion"])],
                reference,
            )
            for output in outputs
        ]
        per_namespace[namespace] = scores

    if not per_namespace:
        raise ValueError("DevEval official log has no scored namespaces")
    recall_at_k = {
        str(k): sum(max(scores[:k]) for scores in per_namespace.values())
        / len(per_namespace)
        for k in ks
    }
    return {
        "released_output_rows": sum(len(rows) for rows in output_groups.values()),
        "released_namespaces": len(output_groups),
        "official_log_rows": len(log_rows),
        "official_scored_namespaces": len(per_namespace),
        "official_excluded_namespaces": len(output_groups) - len(per_namespace),
        "generated_dependency_none_rows": sum(
            row["generated_dependency"] is None for row in log_rows
        ),
        "recall_at_k": recall_at_k,
        "completion_sha256": sha256_file(completion_path),
        "official_log_sha256": sha256_file(log_path),
    }


def artifact_manifest(root: str | Path, pattern: str) -> dict[str, Any]:
    base = Path(root)
    rows = [
        {
            "path": path.relative_to(base).as_posix(),
            "sha256": sha256_file(path),
            "bytes": path.stat().st_size,
        }
        for path in sorted(base.glob(pattern))
        if path.is_file()
    ]
    return {
        "file_count": len(rows),
        "bytes": sum(row["bytes"] for row in rows),
        "manifest_sha256": canonical_sha256(rows),
    }


def label_provenance(benchmark_root: Path) -> dict[str, Any]:
    gold_path = benchmark_root / "labels" / "gold.jsonl"
    rows = read_jsonl(gold_path)
    counts = Counter(
        (str(row["benchmark"]), str(row["label"]), str(row["reason_code"]))
        for row in rows
    )
    native_success_counts = Counter(
        (
            str(row["benchmark"]),
            str(row["label"]),
            (
                "not_available"
                if row.get("native_success") is None
                else str(bool(row["native_success"])).lower()
            ),
        )
        for row in rows
    )
    return {
        "row_count": len(rows),
        "gold_sha256": sha256_file(gold_path),
        "protocol_sha256": sha256_file(benchmark_root / "protocol.json"),
        "prepare_sha256": sha256_file(benchmark_root / "prepare.py"),
        "common_sha256": sha256_file(benchmark_root / "common.py"),
        "counts": [
            {
                "benchmark": benchmark,
                "label": label,
                "reason_code": reason,
                "count": count,
            }
            for (benchmark, label, reason), count in sorted(counts.items())
        ],
        "native_success_crosscheck": [
            {
                "benchmark": benchmark,
                "label": label,
                "native_success": native_success,
                "count": count,
            }
            for (benchmark, label, native_success), count in sorted(
                native_success_counts.items()
            )
        ],
    }


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def package(
    *,
    benchmark_root: Path,
    native_work: Path,
    protocol_path: Path,
    output_root: Path,
    deveval_asset_snapshot: Path,
) -> dict[str, Any]:
    repoexec_all_path = native_work / "repoexec_dir_all.json"
    repoexec_noncontained_path = native_work / "repoexec_dir_noncontained.json"
    deveval_run = native_work / "deveval-run"
    deveval_output = deveval_run / "output"
    data_path = deveval_run / "data.jsonl"

    greedy = score_deveval(
        completion_path=deveval_run
        / "completion.local_infilling.gpt-4-1106-preview_greedy.jsonl",
        log_path=deveval_output
        / "dependency_results.local_infilling.gpt-4-1106-preview_greedy.jsonl",
        data_path=data_path,
        ks=(1,),
    )
    multi = score_deveval(
        completion_path=deveval_run
        / "completion.local_infilling.gpt-4-1106-preview.jsonl",
        log_path=deveval_output
        / "dependency_results.local_infilling.gpt-4-1106-preview.merged.jsonl",
        data_path=data_path,
        ks=(3, 5, 10),
    )
    repoexec_all = json.loads(repoexec_all_path.read_text(encoding="utf-8"))
    repoexec_noncontained = json.loads(
        repoexec_noncontained_path.read_text(encoding="utf-8")
    )
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    provenance = label_provenance(benchmark_root)
    canary_root = deveval_run / "isolated-canary"
    canary_expected_path = canary_root / "expected.jsonl"
    canary_actual_path = canary_root / "actual.jsonl"
    canary_expected = read_jsonl(canary_expected_path)
    canary_actual = read_jsonl(canary_actual_path)
    if len(canary_expected) != 1 or len(canary_actual) != 1:
        raise ValueError("DevEval isolated-copy canary must contain exactly one row")
    canary_fields_equal = {
        field: canary_expected[0][field] == canary_actual[0][field]
        for field in ("namespace", "completion", "generated_dependency")
    }
    if not all(canary_fields_equal.values()):
        raise ValueError("DevEval isolated-copy canary differs from shared-source result")
    expected_gold = protocol["separation"]["sealed_cem_gold_sha256"]
    if provenance["gold_sha256"] != expected_gold:
        raise ValueError("sealed CEM gold hash differs from the native-metric protocol")
    if greedy["official_scored_namespaces"] != multi["official_scored_namespaces"]:
        raise ValueError("DevEval greedy and multi-sample scored namespace sets differ")

    report: dict[str, Any] = {
        "schema_version": "0xreviewer-external-native-metrics-result-v1",
        "run_id": RUN_ID,
        "protocol_sha256": sha256_file(protocol_path),
        "sealed_cem_artifacts_modified": False,
        "cem_label_provenance": provenance,
        "repoexec": {
            "condition": "repoexec-full-context/BasePrompt-phi-2",
            "released_execution_artifacts": artifact_manifest(
                native_work / "repoexec-execution", "results_*.jsonl"
            ),
            "dir_all_functions_official_dir_sh": float(repoexec_all["DIR"]),
            "dir_non_contained_only": float(repoexec_noncontained["DIR"]),
            "aggregate_json": {
                "all_functions_sha256": sha256_file(repoexec_all_path),
                "non_contained_sha256": sha256_file(repoexec_noncontained_path),
            },
        },
        "deveval": {
            "metadata_sha256": sha256_file(data_path),
            "asset_revision": "16ff740d87f5fa97567d6dffd4bcbf299231211c",
            "asset_archives": {
                name: {
                    "sha256": sha256_file(deveval_asset_snapshot / name),
                    "bytes": (deveval_asset_snapshot / name).stat().st_size,
                }
                for name in ("Source_Code.tar.gz", "Dependency_Data.tar.gz")
            },
            "same_candidate_as_cem": {
                "condition": "local_infilling/gpt-4-1106-preview_greedy",
                **greedy,
            },
            "multi_sample_secondary_condition": {
                "condition": "local_infilling/gpt-4-1106-preview",
                "same_candidate_as_cem": False,
                **multi,
            },
            "parallelization_canary": {
                "fields_equal": canary_fields_equal,
                "expected_sha256": sha256_file(canary_expected_path),
                "actual_sha256": sha256_file(canary_actual_path),
            },
        },
    }
    report["result_seal_sha256"] = canonical_sha256(report)
    write_json(output_root / "metrics.json", report)

    rows = [
        {
            "benchmark": "repoexec",
            "condition": "repoexec-full-context/BasePrompt-phi-2",
            "metric": "DIR",
            "k": "",
            "value": report["repoexec"]["dir_all_functions_official_dir_sh"],
            "official_scored_namespaces": "",
            "same_candidate_as_cem": True,
            "note": "official dir.sh --isContained",
        },
        {
            "benchmark": "repoexec",
            "condition": "repoexec-full-context/BasePrompt-phi-2",
            "metric": "DIR",
            "k": "",
            "value": report["repoexec"]["dir_non_contained_only"],
            "official_scored_namespaces": "",
            "same_candidate_as_cem": True,
            "note": "script default; isContained rows excluded",
        },
    ]
    for condition_key, same_candidate in (
        ("same_candidate_as_cem", True),
        ("multi_sample_secondary_condition", False),
    ):
        block = report["deveval"][condition_key]
        for k, value in block["recall_at_k"].items():
            rows.append(
                {
                    "benchmark": "deveval",
                    "condition": block["condition"],
                    "metric": "Recall@k",
                    "k": k,
                    "value": value,
                    "official_scored_namespaces": block[
                        "official_scored_namespaces"
                    ],
                    "same_candidate_as_cem": same_candidate,
                    "note": "official standalone exclusion applied",
                }
            )
    with (output_root / "COMPARISON.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    with (output_root / "LABEL_PROVENANCE.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        fields = ["benchmark", "label", "reason_code", "count"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(report["cem_label_provenance"]["counts"])
    with (output_root / "NATIVE_SUCCESS_CROSSCHECK.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        fields = ["benchmark", "label", "native_success", "count"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(
            report["cem_label_provenance"]["native_success_crosscheck"]
        )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-root", type=Path, required=True)
    parser.add_argument("--native-work", type=Path, required=True)
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("benchmark/native_metrics_protocol.json"),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path(f"benchmark/results/{RUN_ID}"),
    )
    parser.add_argument("--deveval-asset-snapshot", type=Path, required=True)
    args = parser.parse_args(argv)
    result = package(
        benchmark_root=args.benchmark_root.resolve(),
        native_work=args.native_work.resolve(),
        protocol_path=args.protocol.resolve(),
        output_root=args.output_root.resolve(),
        deveval_asset_snapshot=args.deveval_asset_snapshot.resolve(),
    )
    print(
        json.dumps(
            {
                "run_id": result["run_id"],
                "result_seal_sha256": result["result_seal_sha256"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
