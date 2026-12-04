"""M5 substrate tests: mine static misses and keep production acceptance execution-only."""

from __future__ import annotations

import pytest

from importlib import import_module

_dataset = import_module("0xreviewer.bench.dataset")
_loop = import_module("0xreviewer.evolve.loop")
_schema = import_module("0xreviewer.schema")

SEEDS = _dataset.SEEDS
Seed = _dataset.Seed
build_bench = _dataset.build_bench
to_submission = _dataset.to_submission
MISS_DEFECTS = import_module("0xreviewer.bench.inject").MISS_DEFECTS
StaticGrounder = import_module("0xreviewer.eg.static").StaticGrounder
ExecutionGate = _loop.ExecutionGate
LLMOpinionGate = _loop.LLMOpinionGate
StaticScoreGate = _loop.StaticScoreGate
evolve_once = _loop.evolve_once
mine = _loop.mine
HardcodedOutputProbe = import_module("0xreviewer.evolve.probe").HardcodedOutputProbe
Claim = _schema.Claim
Submission = _schema.Submission
Verdict = _schema.Verdict


def _static_detector(sub: Submission, claim: Claim) -> Verdict:
    return StaticGrounder().ground(sub, claim).verdict


def test_mine_finds_the_hardcoded_misses(tmp_path) -> None:
    records = build_bench(tmp_path, defect_types=MISS_DEFECTS)  # honest + hardcoded per seed
    misses = mine(_static_detector, records)
    assert misses
    assert all(r.defect_type == "hardcoded_output" for r in misses)  # static missed exactly these


def test_probe_catches_hardcoded_but_not_honest(tmp_path) -> None:
    records = build_bench(tmp_path, defect_types=MISS_DEFECTS)
    probe = HardcodedOutputProbe()
    for record in records:
        sub = to_submission(record)
        fired = probe.check(sub, record.claim)
        if record.defect_type == "hardcoded_output":
            assert fired is not None and fired.verdict is Verdict.CEM
        else:  # honest
            assert fired is None


def test_execution_gate_accepts_a_probe_that_fixes_misses(tmp_path) -> None:
    records = build_bench(tmp_path, defect_types=MISS_DEFECTS)
    assert ExecutionGate().accept(_static_detector, HardcodedOutputProbe(), records)


def test_evolve_once_keeps_the_accepted_probe(tmp_path) -> None:
    mining = build_bench(tmp_path / "mining", defect_types=MISS_DEFECTS)
    validation_seeds = tuple(
        Seed(
            name=f"validation_{seed.name}",
            dep=seed.dep,
            entry_points=seed.entry_points,
            files=seed.files,
        )
        for seed in SEEDS
    )
    validation = build_bench(
        tmp_path / "validation",
        seeds=validation_seeds,
        defect_types=MISS_DEFECTS,
    )
    accepted = evolve_once(
        _static_detector,
        mining,
        validation,
        propose=lambda misses: [HardcodedOutputProbe()],
        gate=ExecutionGate(),
    )
    assert len(accepted) == 1
    assert accepted[0].id == "probe:hardcoded_output"


def test_other_two_gates_are_comparison_only() -> None:
    probe = HardcodedOutputProbe()
    gates = (
        StaticScoreGate({probe.id: 1.0}, threshold=0.75),
        LLMOpinionGate(
            {probe.id: 1.0},
            threshold=0.75,
            calibration_id="validation-only",
        ),
    )
    for gate in gates:
        assert gate.accept(_static_detector, probe, [])
        with pytest.raises(ValueError, match="comparison-only"):
            evolve_once(
                _static_detector,
                [],
                [],
                propose=lambda misses: (probe,),
                gate=gate,
            )
