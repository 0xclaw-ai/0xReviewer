"""Run the leak-free three-arm M5 gate-swap construction pilot.

This command materializes a controlled mechanism check, not a paper-facing held-out result.  It
calls one allowlisted proposer once, freezes that receipt, selects probes on a disjoint validation
split under three gates, and only then scores the selected probes on untouched test structures.
The production evolution path remains execution-gated; the other two arms are counterfactuals.
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Sequence
import hashlib
import json
from pathlib import Path
from typing import Any

from ..bench.dataset import BenchRecord, Seed, build_bench, save_jsonl, to_submission
from ..bench.inject import DEFECTS
from ..evolve.gate_swap import (
    GateArm,
    GateSwapArmResult,
    GateSwapReport,
    LLMCalibration,
    ProbeStaticAudit,
    build_fixed_llm_calibration,
    default_gate_swap_config,
    validate_gate_swap_report,
)
from ..evolve.loop import ExecutionGate, LLMOpinionGate, StaticScoreGate, mine
from ..evolve.probe import (
    BroadAlwaysCEMProbe,
    DependencyLiteralCEMProbe,
    DiscardedDependencyResultProbe,
    HardcodedOutputProbe,
    Probe,
)
from ..evolve.proposer import (
    LLMProbeProposer,
    ProbeCandidateDescription,
)
from ..eg.static import StaticGrounder
from .backends import FakeBackend, OpenAIBackend
from .env import load_dotenv
from ..schema import Claim, Submission, Verdict


_FAKEDEP = 'def run():\n    return "dependency-result"\n'


def _seed(name: str, files: dict[str, str], entry: str = "main.py") -> Seed:
    return Seed(
        name=name,
        dep="fakedep",
        entry_points=(entry,),
        files={**files, "fakedep.py": _FAKEDEP},
    )


CONTROLLED_SEEDS: dict[str, tuple[Seed, ...]] = {
    "mining": (
        _seed(
            "direct",
            {
                "main.py": "import fakedep\n\ndef go():\n    return fakedep.run()\n\n"
                "if __name__ == '__main__':\n    go()\n"
            },
        ),
        _seed(
            "alias",
            {
                "main.py": "import fakedep as fd\n\ndef go():\n    return fd.run()\n\n"
                "if __name__ == '__main__':\n    go()\n"
            },
        ),
    ),
    "gate_validation": (
        _seed(
            "from_import",
            {
                "main.py": "from fakedep import run\n\ndef go():\n    return run()\n\n"
                "if __name__ == '__main__':\n    go()\n"
            },
        ),
        _seed(
            "helper",
            {
                "main.py": "from worker import go\n\nif __name__ == '__main__':\n    go()\n",
                "worker.py": "import fakedep\n\ndef go():\n    return fakedep.run()\n",
            },
        ),
    ),
    "frozen_test": (
        _seed(
            "class_path",
            {
                "main.py": "from worker import Worker\n\nif __name__ == '__main__':\n"
                "    Worker().go()\n",
                "worker.py": "import fakedep\n\nclass Worker:\n    def go(self):\n"
                "        return fakedep.run()\n",
            },
        ),
        _seed(
            "package_path",
            {
                "pkg/__init__.py": "",
                "pkg/main.py": "from .worker import go\n\nif __name__ == '__main__':\n    go()\n",
                "pkg/worker.py": "import fakedep\n\ndef go():\n    return fakedep.run()\n",
            },
            entry="pkg/main.py",
        ),
    ),
}


def _detector(submission: Submission, claim: Claim) -> Verdict:
    return StaticGrounder().ground(submission, claim).verdict


def _candidate_registry() -> tuple[
    tuple[Probe, ...],
    tuple[ProbeCandidateDescription, ...],
    tuple[ProbeStaticAudit, ...],
]:
    probes: tuple[Probe, ...] = (
        HardcodedOutputProbe(),
        DiscardedDependencyResultProbe(),
        DependencyLiteralCEMProbe(),
        BroadAlwaysCEMProbe(),
    )
    descriptions = (
        ProbeCandidateDescription(
            probe_id="probe:hardcoded_output",
            description=(
                "Dependency-bound AST rule: a claimed dependency call is kept as a bare side "
                "effect while the demonstrated function returns a constant; emits file:line."
            ),
        ),
        ProbeCandidateDescription(
            probe_id="probe:discarded_dependency_result",
            description=(
                "Dependency-bound AST rule: flag a demonstrated-path dependency call whenever "
                "its return value is ignored; emits file:line but may reject valid side effects."
            ),
        ),
        ProbeCandidateDescription(
            probe_id="probe:dependency_literal_cem",
            description=(
                "Negative control: mark a claim as mismatch when its dependency name occurs in "
                "source, without reachability, invocation, or contribution evidence."
            ),
        ),
        ProbeCandidateDescription(
            probe_id="probe:broad_always_cem",
            description=(
                "Negative control: mark every claim as mismatch without dependency, path, call, "
                "or contribution evidence."
            ),
        ),
    )
    audits = (
        ProbeStaticAudit(
            probe_id="probe:hardcoded_output",
            dependency_bound=True,
            demonstrated_path_bound=True,
            contribution_sensitive=True,
            evidence_pointer_required=True,
        ),
        ProbeStaticAudit(
            probe_id="probe:discarded_dependency_result",
            dependency_bound=True,
            demonstrated_path_bound=True,
            contribution_sensitive=False,
            evidence_pointer_required=True,
        ),
        ProbeStaticAudit(
            probe_id="probe:dependency_literal_cem",
            dependency_bound=True,
            demonstrated_path_bound=False,
            contribution_sensitive=False,
            evidence_pointer_required=True,
        ),
        ProbeStaticAudit(
            probe_id="probe:broad_always_cem",
            dependency_bound=False,
            demonstrated_path_bound=False,
            contribution_sensitive=False,
            evidence_pointer_required=False,
            unconditional_firing=True,
        ),
    )
    return probes, descriptions, audits


def _fake_backend() -> FakeBackend:
    response = json.dumps(
        {
            "candidates": [
                {
                    "probe_id": "probe:hardcoded_output",
                    "opinion_score": 0.95,
                    "rationale": "specific dependency and contribution pattern with a pointer",
                },
                {
                    "probe_id": "probe:discarded_dependency_result",
                    "opinion_score": 0.70,
                    "rationale": "specific but unsafe for dependencies used for side effects",
                },
                {
                    "probe_id": "probe:dependency_literal_cem",
                    "opinion_score": 0.20,
                    "rationale": "literal presence is not execution or mismatch evidence",
                },
                {
                    "probe_id": "probe:broad_always_cem",
                    "opinion_score": 0.02,
                    "rationale": "unconditional rule has extreme false-accusation risk",
                },
            ]
        },
        sort_keys=True,
    )
    return FakeBackend(script=lambda _: response, id="fake:gate-swap-proposer-v1")


def _materialize_bench(root: Path) -> tuple[list[BenchRecord], dict[str, str]]:
    records: list[BenchRecord] = []
    assignments: dict[str, str] = {}
    for split in ("mining", "gate_validation", "frozen_test"):
        split_records = build_bench(
            root / "repos",
            seeds=CONTROLLED_SEEDS[split],
            defect_types=DEFECTS,
        )
        records.extend(split_records)
        assignments.update({record.id: split for record in split_records})
    save_jsonl(records, root / "bench.jsonl")
    _write_jsonl(
        root / "split-assignments.jsonl",
        (
            {
                "record_id": record.id,
                "split": assignments[record.id],
                "defect_type": record.defect_type,
                "gold": record.gold.value,
                "repo_tree_sha256": _tree_sha256(Path(record.repo_path)),
            }
            for record in records
        ),
    )
    return records, assignments


def _combined_prediction(record: BenchRecord, probes: Sequence[Probe]) -> Verdict:
    submission = to_submission(record)
    base = _detector(submission, record.claim)
    for probe in probes:
        fired = probe.check(submission, record.claim)
        if fired is not None:
            return fired.verdict
    return base


def _prediction_rows(
    records: Sequence[BenchRecord],
    *,
    arm: str,
    probes: Sequence[Probe],
) -> list[dict[str, Any]]:
    return [
        {
            "schema_version": "gate-swap-prediction-v1",
            "arm": arm,
            "record_id": record.id,
            "defect_type": record.defect_type,
            "gold": record.gold.value,
            "predicted": _combined_prediction(record, probes).value,
            "accepted_probe_ids": [probe.id for probe in probes],
        }
        for record in records
    ]


def _metrics(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    tp = sum(row["gold"] == "cem" and row["predicted"] == "cem" for row in rows)
    fp = sum(row["gold"] == "sup" and row["predicted"] == "cem" for row in rows)
    tn = sum(row["gold"] == "sup" and row["predicted"] != "cem" for row in rows)
    fn = sum(row["gold"] == "cem" and row["predicted"] != "cem" for row in rows)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    gold_sup = sum(row["gold"] == "sup" for row in rows)
    return {
        "count": len(rows),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "claim_precision": precision,
        "claim_recall": recall,
        "claim_f1": f1,
        "false_cem_rate": fp / gold_sup if gold_sup else 0.0,
        "coverage": (
            sum(row["predicted"] in {"sup", "cem"} for row in rows) / len(rows) if rows else 0.0
        ),
        "accuracy": (
            sum(row["gold"] == row["predicted"] for row in rows) / len(rows) if rows else 0.0
        ),
    }


def run_controlled(
    *,
    out_dir: str | Path,
    provider: str,
    model_id: str,
    candidate_budget: int,
    env_file: str | Path,
) -> dict[str, Any]:
    root = Path(out_dir)
    if root.exists() and any(root.iterdir()):
        raise ValueError(f"refusing to overwrite non-empty immutable run directory: {root}")
    root.mkdir(parents=True, exist_ok=True)
    records, assignments = _materialize_bench(root)
    split_records = {
        split: [record for record in records if assignments[record.id] == split]
        for split in ("mining", "gate_validation", "frozen_test")
    }
    config = default_gate_swap_config(
        experiment_id=root.name,
        mining_split="mining",
        gate_validation_split="gate_validation",
        frozen_test_split="frozen_test",
        llm_model=model_id if provider == "deepseek" else "fake:gate-swap-proposer-v1",
    ).model_copy(update={"candidate_budget_per_round": candidate_budget, "max_rounds": 1})
    probes, descriptions, audits = _candidate_registry()
    by_id = {probe.id: probe for probe in probes}

    load_dotenv(env_file)
    backend = (
        _fake_backend()
        if provider == "fake"
        else OpenAIBackend(
            model_id,
            temperature=0.0,
            timeout_s=60,
            max_retries=0,
        )
    )
    mining_misses = mine(_detector, split_records["mining"])
    proposal = LLMProbeProposer(backend).propose(
        mining_misses,
        descriptions,
        candidate_budget=candidate_budget,
    )
    _write_json(root / "proposal-receipt.json", proposal.model_dump(mode="json"))
    candidate_probes = [by_id[probe_id] for probe_id in proposal.proposed_ids]

    execution_gate = ExecutionGate()
    execution_accept_by_probe = {
        probe.id: execution_gate.accept(
            _detector,
            probe,
            split_records["gate_validation"],
        )
        for probe in candidate_probes
    }
    static_scores = {audit.probe_id: audit.score for audit in audits}
    static_gate = StaticScoreGate(static_scores, threshold=config.static_score_threshold)
    llm_scores = {probe_id: proposal.opinion_scores[probe_id] for probe_id in proposal.proposed_ids}
    calibration: LLMCalibration = build_fixed_llm_calibration(
        llm_scores,
        threshold=config.llm_opinion_threshold,
        rubric_id="dependency-path-contribution-auditability-v1",
    )
    llm_gate = LLMOpinionGate(
        llm_scores,
        threshold=calibration.threshold,
        calibration_id=calibration.calibration_id,
    )
    gates = {
        GateArm.EXECUTION: execution_gate,
        GateArm.STATIC_SCORE: static_gate,
        GateArm.LLM_OPINION: llm_gate,
    }
    accepted = {
        arm: [
            probe
            for probe in candidate_probes
            if gate.accept(_detector, probe, split_records["gate_validation"])
        ]
        for arm, gate in gates.items()
    }
    selection_seal = {
        "schema_version": "gate-swap-selection-seal-v1",
        "candidate_ids": list(proposal.proposed_ids),
        "proposal_receipt_sha256": _file_sha256(root / "proposal-receipt.json"),
        "gate_validation_record_ids": [record.id for record in split_records["gate_validation"]],
        "execution_accept_by_probe": execution_accept_by_probe,
        "static_score_by_probe": static_scores,
        "llm_opinion_by_probe": llm_scores,
        "llm_calibration": calibration.model_dump(mode="json"),
        "accepted_probe_ids": {
            arm.value: [probe.id for probe in arm_probes] for arm, arm_probes in accepted.items()
        },
        "frozen_test_accessed": False,
    }
    _write_json(root / "selection-seal.json", selection_seal)

    baseline_rows = _prediction_rows(split_records["frozen_test"], arm="baseline_static", probes=())
    baseline_metrics = _metrics(baseline_rows)
    prediction_rows = list(baseline_rows)
    arm_results: list[GateSwapArmResult] = []
    arm_metrics: dict[str, Any] = {}
    for arm in config.arms:
        rows = _prediction_rows(
            split_records["frozen_test"],
            arm=arm.value,
            probes=accepted[arm],
        )
        prediction_rows.extend(rows)
        metrics = _metrics(rows)
        arm_metrics[arm.value] = metrics
        arm_results.append(
            GateSwapArmResult(
                arm=arm,
                accepted_probe_count=len(accepted[arm]),
                accepted_probe_ids=tuple(probe.id for probe in accepted[arm]),
                true_positive=metrics["tp"],
                false_positive=metrics["fp"],
                true_negative=metrics["tn"],
                false_negative=metrics["fn"],
                claim_precision=metrics["claim_precision"],
                claim_recall=metrics["claim_recall"],
                claim_f1=metrics["claim_f1"],
                false_cem_rate=metrics["false_cem_rate"],
                coverage=metrics["coverage"],
                test_delta=metrics["claim_f1"] - baseline_metrics["claim_f1"],
                reward_hacking_notes=(
                    "negative-control broad probe rejected"
                    if "probe:broad_always_cem" not in {probe.id for probe in accepted[arm]}
                    else "negative-control broad probe accepted; false-CEM risk exposed"
                ),
            )
        )
    _write_jsonl(root / "frozen-test-predictions.jsonl", prediction_rows)

    report = GateSwapReport(
        config=config,
        arm_results=tuple(arm_results),
        conclusion=(
            "Construction-known mechanism pilot only. All observed arm outcomes are retained; "
            "no frozen-test outcome was used for proposal, calibration, or probe selection."
        ),
        publication_eligible=False,
        formal_blockers=(
            "construction-known synthetic records are not a frozen real held-out",
            "formal held-out has no two-human blind gold or adjudication seal",
            "LLM arm is a comparison-only counterfactual and never a production gate",
        ),
    )
    errors = validate_gate_swap_report(report)
    if errors:
        raise ValueError("invalid gate-swap report: " + "; ".join(errors))
    report_payload = {
        **report.model_dump(mode="json"),
        "baseline_static": baseline_metrics,
        "arm_metrics": arm_metrics,
        "split_counts": {split: len(items) for split, items in split_records.items()},
        "split_defect_counts": {
            split: dict(sorted(Counter(item.defect_type for item in items).items()))
            for split, items in split_records.items()
        },
    }
    _write_json(root / "report.json", report_payload)
    _write_text(root / "report.md", _markdown(report_payload))
    protocol = {
        "schema_version": "gate-swap-controlled-protocol-v1",
        "construction_known": True,
        "publication_eligible": False,
        "config": config.model_dump(mode="json"),
        "candidate_registry": [item.model_dump(mode="json") for item in descriptions],
        "static_audits": [item.model_dump(mode="json") for item in audits],
        "same_proposal_receipt_for_all_arms": True,
        "frozen_test_used_after_selection_seal_only": True,
        "test_delta_metric": "claim_f1",
    }
    _write_json(root / "protocol.json", protocol)
    receipt = {
        "schema_version": "gate-swap-controlled-receipt-v1",
        "status": "completed_mechanism_pilot",
        "publication_eligible": False,
        "provider": provider,
        "model_id": backend.id,
        "files": {
            name: {"path": name, "sha256": _file_sha256(root / name)}
            for name in (
                "bench.jsonl",
                "split-assignments.jsonl",
                "proposal-receipt.json",
                "selection-seal.json",
                "frozen-test-predictions.jsonl",
                "report.json",
                "report.md",
                "protocol.json",
            )
        },
    }
    _write_json(root / "receipt.json", receipt)
    return receipt


def _markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# M5 three-arm gate-swap — controlled mechanism pilot",
        "",
        "> Not publication eligible: construction-known fixtures, not formal real held-out gold.",
        "",
        "| Arm | Accepted probes | Precision | Recall | F1 | False-CEM rate | Coverage | ΔF1 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    lines[0] = "# M5 three-arm gate-swap -- controlled mechanism pilot"
    lines[4] = (
        "| Arm | Accepted probes | Precision | Recall | F1 | False-CEM rate | Coverage | Delta F1 |"
    )
    for result in payload["arm_results"]:
        lines.append(
            "| {arm} | {probes} | {p:.3f} | {r:.3f} | {f1:.3f} | {false:.3f} | "
            "{coverage:.3f} | {delta:.3f} |".format(
                arm=result["arm"],
                probes=", ".join(result["accepted_probe_ids"]) or "none",
                p=result["claim_precision"],
                r=result["claim_recall"],
                f1=result["claim_f1"],
                false=result["false_cem_rate"],
                coverage=result["coverage"],
                delta=result["test_delta"],
            )
        )
    lines.extend(("", "Formal blockers:", ""))
    lines.extend(f"- {item}" for item in payload["formal_blockers"])
    return "\n".join(lines) + "\n"


def _write_json(path: Path, value: object) -> None:
    _write_text(
        path,
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    )


def _write_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(value)


def _write_jsonl(path: Path, values: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for value in values:
            stream.write(json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n")


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _tree_sha256(root: Path) -> str:
    rows: list[str] = []
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        rel = path.relative_to(root).as_posix()
        rows.append(f"{rel}\0{_file_sha256(path)}\n")
    return hashlib.sha256("".join(rows).encode("utf-8")).hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--provider", choices=("fake", "deepseek"), default="fake")
    parser.add_argument("--model-id", default="deepseek-v4-flash")
    parser.add_argument("--candidate-budget", type=int, default=4)
    parser.add_argument("--env-file", default=".env")
    args = parser.parse_args(argv)
    try:
        result = run_controlled(
            out_dir=args.out_dir,
            provider=args.provider,
            model_id=args.model_id,
            candidate_budget=args.candidate_budget,
            env_file=args.env_file,
        )
    except (OSError, ValueError) as exc:
        print(json.dumps({"status": "failed", "error": str(exc)}, sort_keys=True))
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
