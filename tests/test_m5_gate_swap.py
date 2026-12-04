"""Gate-swap registration, isolation, and fail-closed arm tests."""

from __future__ import annotations

import hashlib
from importlib import import_module
import json

import pytest

_gate_swap = import_module("0xreviewer.evolve.gate_swap")
_loop = import_module("0xreviewer.evolve.loop")
_probe = import_module("0xreviewer.evolve.probe")

GateArm = _gate_swap.GateArm
GateSwapArmResult = _gate_swap.GateSwapArmResult
GateSwapReport = _gate_swap.GateSwapReport
build_fixed_llm_calibration = _gate_swap.build_fixed_llm_calibration
default_gate_swap_config = _gate_swap.default_gate_swap_config
validate_gate_swap_report = _gate_swap.validate_gate_swap_report
LLMOpinionGate = _loop.LLMOpinionGate
StaticScoreGate = _loop.StaticScoreGate
evolve_once = _loop.evolve_once
BroadAlwaysCEMProbe = _probe.BroadAlwaysCEMProbe
HardcodedOutputProbe = _probe.HardcodedOutputProbe
run_controlled = import_module("0xreviewer.harness.gate_swap_experiment").run_controlled
Verdict = import_module("0xreviewer.schema").Verdict


def test_gate_swap_requires_all_arms_and_three_disjoint_splits() -> None:
    config = default_gate_swap_config(
        experiment_id="m5b",
        mining_split="mine",
        gate_validation_split="gate",
        frozen_test_split="test",
    )
    assert set(config.arms) == set(GateArm)
    assert "frozen_test_unused_until_final" in config.leak_free_checks

    with pytest.raises(ValueError, match="disjoint"):
        default_gate_swap_config(
            experiment_id="bad",
            mining_split="mine",
            gate_validation_split="mine",
            frozen_test_split="test",
        )
    with pytest.raises(ValueError, match="non-empty"):
        default_gate_swap_config(
            experiment_id="bad",
            mining_split="",
            gate_validation_split="gate",
            frozen_test_split="test",
        )


def test_comparison_gates_consume_only_frozen_score_maps() -> None:
    hardcoded = HardcodedOutputProbe()
    broad = BroadAlwaysCEMProbe()
    score_map = {hardcoded.id: 1.0, broad.id: 0.0}
    gates = (
        StaticScoreGate(score_map, threshold=0.75),
        LLMOpinionGate(score_map, threshold=0.75, calibration_id="validation-only"),
    )
    for gate in gates:
        assert gate.accept(lambda submission, claim: Verdict.INC, hardcoded, [])
        assert not gate.accept(lambda submission, claim: Verdict.INC, broad, [])


def test_comparison_gates_cannot_enter_production_evolution() -> None:
    gate = StaticScoreGate({"probe:hardcoded_output": 1.0}, threshold=0.75)
    with pytest.raises(ValueError, match="comparison-only"):
        evolve_once(
            lambda submission, claim: Verdict.INC,
            [],
            [],
            propose=lambda misses: (HardcodedOutputProbe(),),
            gate=gate,
        )


def test_llm_threshold_is_fixed_without_execution_targets() -> None:
    calibration = build_fixed_llm_calibration(
        {"specific": 0.9, "broad": 0.2},
        threshold=0.75,
        rubric_id="probe-quality-v1",
    )
    assert calibration.threshold == 0.75
    assert calibration.execution_targets_used is False
    assert calibration.rubric_id == "probe-quality-v1"


def test_gate_swap_report_requires_every_registered_arm() -> None:
    config = default_gate_swap_config(
        experiment_id="m5b",
        mining_split="mine",
        gate_validation_split="gate",
        frozen_test_split="test",
    )
    execution = GateSwapArmResult(
        arm=GateArm.EXECUTION,
        accepted_probe_count=1,
        claim_precision=1.0,
        claim_recall=0.5,
        claim_f1=2 / 3,
        false_cem_rate=0.0,
        coverage=1.0,
        test_delta=0.1,
    )
    report = GateSwapReport(
        config=config,
        arm_results=(execution,),
        conclusion="execution arm smoke only; comparison arms are not implemented",
    )
    assert validate_gate_swap_report(report) == [
        "report must contain one result for each registered gate arm"
    ]


def test_controlled_runner_seals_selection_before_test_scoring(tmp_path) -> None:
    receipt = run_controlled(
        out_dir=tmp_path / "m5",
        provider="fake",
        model_id="unused",
        candidate_budget=4,
        env_file=tmp_path / "missing.env",
    )
    assert receipt["status"] == "completed_mechanism_pilot"
    assert receipt["publication_eligible"] is False

    report = json.loads((tmp_path / "m5" / "report.json").read_text(encoding="utf-8"))
    assert {row["arm"] for row in report["arm_results"]} == {arm.value for arm in GateArm}
    assert report["split_counts"] == {
        "frozen_test": 8,
        "gate_validation": 8,
        "mining": 8,
    }
    seal = json.loads((tmp_path / "m5" / "selection-seal.json").read_text(encoding="utf-8"))
    assert seal["frozen_test_accessed"] is False
    assert "validation_target_by_probe" not in seal
    assert seal["llm_calibration"]["execution_targets_used"] is False
    assert len(seal["candidate_ids"]) == 4
    assert seal["accepted_probe_ids"]["execution"] != seal["accepted_probe_ids"][
        "calibrated_llm"
    ]
    predictions = (tmp_path / "m5" / "frozen-test-predictions.jsonl").read_text(encoding="utf-8")
    assert len(predictions.splitlines()) == 32
    for item in receipt["files"].values():
        assert hashlib.sha256((tmp_path / "m5" / item["path"]).read_bytes()).hexdigest() == item[
            "sha256"
        ]
