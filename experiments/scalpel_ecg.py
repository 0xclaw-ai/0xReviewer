"""Scalpel behind the evidence completeness gate (camera-ready Table S12).

A post-hoc replay on the sealed 144-claim controlled suite. Scalpel's own graph receipts,
matcher and verdicts are kept; only the gate is placed in front of them.

* ``scalpel_plus_ecg`` applies the parse and bind factors and the route check of the submitted
  gate. On this suite it leaves every Scalpel verdict unchanged.
* ``scalpel_plus_ecg_unresolved_abstention`` (the table's "Scalpel + ECG") also turns a Scalpel
  mismatch into INC unless the recovered call graph names every call in the bound region. It
  reads no target dependency, adds no call edge and creates no SUP.

    python -m experiments.scalpel_ecg score
    python -m experiments.scalpel_ecg predict [--inputs FILE] [--cases-root DIR]

``score`` is offline. It checks every seal, rescores the sealed predictions against the gold
labels with the original metric code (10,000 cluster-bootstrap resamples, seed 0) and compares
the result with the sealed metrics. ``predict`` replays the gate and needs the private inputs
and candidate directories written by ``python -m benchmark.prepare``; the new prediction files
must equal the sealed ones byte for byte. Neither command calls a model.
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter
from importlib import import_module
import json
from pathlib import Path
from typing import Any

from benchmark.checker_common import dependency_matches, dotted_name, synthesise_analysis_source
from benchmark.common import (
    artifact_hash,
    canonical_sha256,
    dependency_aliases,
    read_json,
    read_jsonl,
    sha256_file,
    sha256_text,
    validate_label_free,
    write_json,
    write_jsonl,
)
from benchmark.score import _cluster_difference_bootstrap, _metrics, _percentile_interval

_evidence_completeness = import_module("0xreviewer.eg.evidence_completeness")
_repository_survey = import_module("0xreviewer.eg.repository_survey")
_schema = import_module("0xreviewer.schema")

EvidenceQueryAtom = import_module("0xreviewer.claims.evidence_query").EvidenceQueryAtom
inspect_python_evidence = _evidence_completeness.inspect_python_evidence
RepositoryEvidenceSurveyor = _repository_survey.RepositoryEvidenceSurveyor
Claim = _schema.Claim
Submission = _schema.Submission

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "camera-ready" / "scalpel-ecg"
PROTOCOL = RESULTS / "protocol.json"
BENCH = ROOT / "benchmark"
PREPARE = BENCH / "results" / "external-cem-3bench-v1" / "prepare_receipt.json"
SCALPEL_RUN = BENCH / "results" / "external-cem-3bench-v3-packaged-checkers"
SCALPEL = SCALPEL_RUN / "predictions" / "scalpel_callgraph.jsonl"
OURS_RUN = BENCH / "results" / "external-cem-3bench-v4-completeness-gate-posthoc"
OURS = OURS_RUN / "predictions" / "0xreviewer_atomic.jsonl"
GOLD = BENCH / "labels" / "gold.jsonl"
INPUTS = BENCH / "work" / "private_inputs.jsonl"
METHODS = (
    "scalpel_original",
    "scalpel_plus_ecg",
    "scalpel_plus_ecg_unresolved_abstention",
    "0xreviewer_original",
)
# Paper labels of the Table S12 rows that come from this replay.
TABLE_ROWS = {
    "scalpel_original": "Scalpel",
    "scalpel_plus_ecg_unresolved_abstention": "Scalpel + ECG",
    "0xreviewer_original": "0xReviewer",
}


def by_id(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    result = {row["case_id"]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError("duplicate case IDs")
    return result


def bound_region(source: str, anchor: str, scope: str) -> ast.AST:
    """Return exactly the uniquely bound syntax region, not a dependency match."""
    tree = ast.parse(source)
    if scope == "module":
        return tree
    matches: list[ast.AST] = []

    class Visitor(ast.NodeVisitor):
        def __init__(self) -> None:
            self.stack: list[str] = []

        def visit_ClassDef(self, node: ast.ClassDef) -> None:
            self.stack.append(node.name)
            self.generic_visit(node)
            self.stack.pop()

        def visit_FunctionDef(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
            qualified = ".".join((*self.stack, node.name))
            if qualified == anchor or qualified.endswith("." + anchor):
                matches.append(node)
            self.stack.append(node.name)
            self.generic_visit(node)
            self.stack.pop()

        visit_AsyncFunctionDef = visit_FunctionDef

    Visitor().visit(tree)
    if len(matches) != 1:
        raise ValueError("region must be uniquely bound before call accounting")
    return matches[0]


def call_accounting(region: ast.AST, recovered_callees: list[str]) -> dict[str, Any]:
    """A necessary syntactic accounting check, not a soundness certificate.

    No target dependency is read. Every syntactic call must have a name that the original
    adapter's ``dependency_matches`` maps to an original anchor callee. Nested callables and
    branches are over-approximated, and an indirect call without a name forces abstention. No
    call edge and no SUP can be produced here.
    """
    calls = []
    unresolved = []
    for node in ast.walk(region):
        if not isinstance(node, ast.Call):
            continue
        name = dotted_name(node.func)
        item = {"name": name, "line": node.lineno}
        calls.append(item)
        if name is None or not any(dependency_matches(name, edge) for edge in recovered_callees):
            unresolved.append(item)
    return {
        "call_count": len(calls),
        "unresolved": unresolved,
        "all_calls_accounted_for": not unresolved,
    }


def changed_verdict(
    original: str, ecg_complete: bool, all_accounted: bool, conservative: bool = False
) -> str:
    if not ecg_complete:
        return "inc"
    if conservative and original == "cem" and not all_accounted:
        return "inc"
    return original


def verify_sources() -> dict[str, Any]:
    """Check the protocol's data commitments and the seals of both original runs."""
    protocol = read_json(PROTOCOL)
    for key, path in (
        ("scalpel_predictions_sha256", SCALPEL),
        ("ours_predictions_sha256", OURS),
        ("prepare_receipt_sha256", PREPARE),
    ):
        if sha256_file(path) != protocol[key]:
            raise ValueError(f"frozen artifact changed: {key}")
    if protocol["inputs_sha256"] != read_json(PREPARE)["private_inputs_sha256"]:
        raise ValueError("protocol and prepare receipt commit to different inputs")
    scalpel_seal = read_json(SCALPEL_RUN / "run_manifest.json")["prediction_files"]
    if sha256_file(SCALPEL) != scalpel_seal["scalpel_callgraph"]:
        raise ValueError("original Scalpel prediction seal differs")
    if sha256_file(OURS) != read_json(OURS_RUN / "prediction_seal.json")["predictions_sha256"]:
        raise ValueError("original 0xReviewer prediction seal differs")
    return protocol


def verify_seal() -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    """Check the sealed replay and return its receipt and prediction rows."""
    receipt = read_json(RESULTS / "prediction_seal.json")
    if receipt["gold_loaded"] or receipt["protocol_sha256"] != sha256_file(PROTOCOL):
        raise ValueError("invalid prediction protocol binding")
    body = {key: value for key, value in receipt.items() if key != "receipt_sha256"}
    if canonical_sha256(body) != receipt["receipt_sha256"]:
        raise ValueError("prediction seal self-hash failed")
    if sha256_file(RESULTS / "evidence_audit.jsonl") != receipt["evidence_audit_sha256"]:
        raise ValueError("evidence audit changed")
    rows = {}
    for method, digest in receipt["prediction_files"].items():
        path = RESULTS / "predictions" / f"{method}.jsonl"
        if sha256_file(path) != digest:
            raise ValueError(f"prediction changed: {method}")
        rows[method] = read_jsonl(path)
    return receipt, rows


def predict(
    inputs: Path = INPUTS, cases_root: Path | None = None, out: Path | None = None
) -> dict[str, Any]:
    """Replay the gate on the prepared candidates; never reads a label."""
    out = (out or ROOT / "runs" / "scalpel-ecg").resolve()
    protocol = verify_sources()
    receipt, _ = verify_seal()
    if not inputs.is_file() or sha256_file(inputs) != protocol["inputs_sha256"]:
        raise FileNotFoundError(
            f"{inputs} is missing or differs from the sealed inputs; "
            "run python -m benchmark.prepare"
        )
    inputs_by_id = by_id(read_jsonl(inputs))
    scalpel = by_id(read_jsonl(SCALPEL))
    ours = by_id(read_jsonl(OURS))
    if len(inputs_by_id) != 144 or not (set(inputs_by_id) == set(scalpel) == set(ours)):
        raise ValueError("the replay needs the identical complete 144-case cohort")
    output: dict[str, list[dict[str, Any]]] = {method: [] for method in METHODS}
    audit = []
    for case_id, value in sorted(inputs_by_id.items()):
        validate_label_free(value)
        baseline = scalpel[case_id]
        for original in (baseline, ours[case_id]):
            if original["input_sha256"] != value["input_sha256"]:
                raise ValueError("original prediction and input identities differ")
        case_dir = cases_root / case_id if cases_root else Path(value["repo_path"])
        if not case_dir.is_dir():
            raise FileNotFoundError(f"candidate missing: {case_dir}; pass --cases-root")
        actual_hash = artifact_hash(case_dir)
        if actual_hash != value["repo_artifact_sha256"]:
            raise ValueError(f"candidate bytes differ from the sealed artifact: {case_id}")
        analysis = synthesise_analysis_source(case_dir, value["claim"]["demo_anchor"])
        if sha256_text(analysis) != baseline["receipt"]["analysis_source_sha256"]:
            raise ValueError(f"Scalpel analysis source differs: {case_id}")
        source = (case_dir / "main.py").read_text(encoding="utf-8")
        scope = value["submission"]["meta"].get("evidence_scope")
        if scope is None and value.get("protected_source") is True:
            scope = "module"
        claim = Claim.model_validate(value["claim"])
        completeness = inspect_python_evidence(
            source, claim.demo_anchor, scope=scope, pointer="main.py"
        )
        route_complete = False
        if completeness.complete:
            # The route is computed as in the original gate; its observations never enter
            # Scalpel's output.
            survey = RepositoryEvidenceSurveyor().survey(
                Submission.model_validate(dict(value["submission"], repo_path=str(case_dir))),
                (EvidenceQueryAtom(name=claim.dependency,
                                   aliases=dependency_aliases(claim.dependency)),),
                claim=claim,
            )
            route_complete = "main.py" in survey.entry_files and len(survey.atoms) == 1
        ecg = completeness.complete and route_complete
        accounting: dict[str, Any] = {
            "call_count": None,
            "unresolved": [],
            "all_calls_accounted_for": False,
        }
        if ecg:
            region = bound_region(source, claim.demo_anchor, completeness.scope.value)
            accounting = call_accounting(region, baseline["receipt"]["callees"])
        audit.append({
            "case_id": case_id,
            "benchmark": value["benchmark"],
            "repo_artifact_sha256": actual_hash,
            "main_py_sha256": sha256_file(case_dir / "main.py"),
            "analysis_source_sha256": sha256_text(analysis),
            "completeness_status": completeness.status.value,
            "route_complete": route_complete,
            "ecg_pass": ecg,
            "original_verdict": baseline["verdict"],
            "original_anchor_nodes": baseline["receipt"]["anchor_nodes"],
            "call_accounting": accounting,
        })
        for method in METHODS:
            if method == "0xreviewer_original":
                verdict = ours[case_id]["verdict"]
            elif method == "scalpel_original":
                verdict = baseline["verdict"]
            else:
                verdict = changed_verdict(
                    baseline["verdict"],
                    ecg,
                    accounting["all_calls_accounted_for"],
                    method.endswith("unresolved_abstention"),
                )
            output[method].append({
                "case_id": case_id,
                "benchmark": value["benchmark"],
                "cluster_id": value["cluster_id"],
                "input_sha256": value["input_sha256"],
                "method_id": method,
                "verdict": verdict,
                "original_scalpel_verdict": baseline["verdict"],
                "ecg_pass": ecg,
            })
    for method, rows in output.items():
        write_jsonl(out / "predictions" / f"{method}.jsonl", rows)
    write_jsonl(out / "evidence_audit.jsonl", audit)
    files = {method: sha256_file(out / "predictions" / f"{method}.jsonl") for method in METHODS}
    audit_hash = sha256_file(out / "evidence_audit.jsonl")
    result = {
        "experiment": "scalpel-ecg replay",
        "n": len(inputs_by_id),
        "gold_loaded": False,
        "model_calls": 0,
        "prediction_files": files,
        "evidence_audit_sha256": audit_hash,
        "verdict_counts": {
            method: dict(Counter(row["verdict"] for row in rows)) for method, rows in output.items()
        },
        "matches_sealed": files == receipt["prediction_files"]
        and audit_hash == receipt["evidence_audit_sha256"],
    }
    write_json(out / "replay_receipt.json", result)
    return result


def score(out: Path | None = None) -> dict[str, Any]:
    """Rescore the sealed replay and compare every statistic with the sealed metrics."""
    out = (out or ROOT / "runs" / "scalpel-ecg").resolve()
    verify_sources()
    _, rows = verify_seal()
    # The labels are read only after every seal check.
    if sha256_file(GOLD) != read_json(PREPARE)["gold_commitment_sha256"]:
        raise ValueError("gold labels differ from the manuscript commitment")
    gold = by_id(read_jsonl(GOLD))
    if any(set(by_id(value)) != set(gold) for value in rows.values()):
        raise ValueError("prediction and gold cohorts differ")
    metrics = {method: _metrics(value, gold) for method, value in rows.items()}
    breakdown = {}
    for benchmark in ("repoexec", "deveval", "appworld"):
        subset = {key: value for key, value in gold.items() if value["benchmark"] == benchmark}
        breakdown[benchmark] = {
            method: _metrics([row for row in value if row["case_id"] in subset], subset)
            for method, value in rows.items()
        }
    ours = by_id(rows["0xreviewer_original"])
    ours_exact = metrics["0xreviewer_original"]["exact_accuracy"]["value"]
    pairs = {}
    for method in METHODS[:-1]:
        differences = _cluster_difference_bootstrap(ours, by_id(rows[method]), gold)
        pairs[method] = {
            "difference_ours_minus_comparator": ours_exact
            - metrics[method]["exact_accuracy"]["value"],
            "cluster_bootstrap95": _percentile_interval(differences),
        }
    original = by_id(rows["scalpel_original"])
    transitions = {
        method: dict(Counter(f"{original[row['case_id']]['verdict']}->{row['verdict']}"
                             for row in value))
        for method, value in rows.items()
        if method.startswith("scalpel")
    }
    recomputed = {
        "metrics": metrics,
        "by_benchmark": breakdown,
        "paired_accuracy": pairs,
        "transitions": transitions,
    }
    sealed = read_json(RESULTS / "metrics.json")
    differing = [key for key, value in recomputed.items() if value != sealed[key]]
    table = {}
    for method, value in metrics.items():
        cem = value["strict_cem"]
        table[method] = {
            "row": TABLE_ROWS.get(method, "Scalpel, parse and bind factors only"),
            "exact": round(value["exact_accuracy"]["value"], 3),
            "macro_f1": round(value["macro_f1"], 3),
            "cem_f1": round(cem["f1"], 3),
            "false_cem": round(cem["false_cem_rate"]["value"], 3),
            "answered": sum(row["verdict"] != "inc" for row in rows[method]),
        }
    result = {
        "experiment": "scalpel-ecg score",
        "n": len(gold),
        "model_calls": 0,
        "table": table,
        "transitions": transitions,
        "matches_sealed": not differing,
        "differing_sections": differing,
    }
    write_json(out / "metrics.json", {**recomputed, **result})
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    score_parser = commands.add_parser("score", help="offline: verify seals, rescore, compare")
    score_parser.add_argument("--out", type=Path, help="default: runs/scalpel-ecg")
    predict_parser = commands.add_parser("predict", help="replay the gate on prepared inputs")
    predict_parser.add_argument("--inputs", type=Path, default=INPUTS)
    predict_parser.add_argument(
        "--cases-root", type=Path, help="one folder per case (default: each input's repo_path)"
    )
    predict_parser.add_argument("--out", type=Path, help="default: runs/scalpel-ecg")
    args = parser.parse_args(argv)
    if args.command == "score":
        result = score(args.out)
    else:
        result = predict(args.inputs, args.cases_root, args.out)
    print(json.dumps(result, indent=2))
    return 0 if result["matches_sealed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
