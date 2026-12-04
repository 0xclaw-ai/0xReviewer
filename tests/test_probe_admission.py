"""Construction-known injection and deterministic execution-only admission tests."""

from __future__ import annotations

import ast
from importlib import import_module

import pytest

_dataset = import_module("0xreviewer.bench.dataset")
_inject = import_module("0xreviewer.bench.inject")
_loop = import_module("0xreviewer.evolve.loop")
_schema = import_module("0xreviewer.schema")

SEEDS = _dataset.SEEDS
build_bench = _dataset.build_bench
load_jsonl = _dataset.load_jsonl
save_jsonl = _dataset.save_jsonl
to_submission = _dataset.to_submission
MISS_DEFECTS = _inject.MISS_DEFECTS
inject = _inject.inject
ExecutionGate = _loop.ExecutionGate
Gate = _loop.Gate
evolve_once = _loop.evolve_once
mine = _loop.mine
HardcodedOutputProbe = import_module("0xreviewer.evolve.probe").HardcodedOutputProbe
verify_claim = import_module("0xreviewer.reviewer").verify_claim
Claim = _schema.Claim
ClaimVerdict = _schema.ClaimVerdict
Submission = _schema.Submission
Verdict = _schema.Verdict


def _static_detector(submission: Submission, claim: Claim) -> Verdict:
    return verify_claim(submission, claim).verdict.verdict


class _BroadCEMProbe:
    id = "probe:broad-cem"

    def check(self, submission: Submission, claim: Claim) -> ClaimVerdict:
        return ClaimVerdict(claim_id=claim.id, verdict=Verdict.CEM, rung="test")


class _RecordingGate(Gate):
    def __init__(self) -> None:
        self.record_ids: tuple[str, ...] = ()

    def accept(self, detector, probe, records) -> bool:
        self.record_ids = tuple(record.id for record in records)
        return True


def test_injection_is_syntax_valid_and_gold_is_construction_known(tmp_path) -> None:
    records = build_bench(tmp_path)
    assert {record.gold for record in records} == {Verdict.SUP, Verdict.CEM}
    for record in records:
        for path in record.entry_points:
            ast.parse((tmp_path / record.id / path).read_text(encoding="utf-8"))


def test_injection_guards_reject_silent_mislabels() -> None:
    with pytest.raises(ValueError, match="no use to neutralize"):
        inject({"main.py": "import other\nother.run()\n"}, "dep", "dead_import")
    with pytest.raises(ValueError, match="no import to remove"):
        inject({"main.py": "import other\nother.run()\n"}, "dep", "absent")
    with pytest.raises(ValueError, match="star import"):
        inject({"main.py": "from dep import *\nrun()\n"}, "dep", "dead_import")


def test_benchmark_jsonl_roundtrip(tmp_path) -> None:
    records = build_bench(tmp_path / "repos")
    destination = tmp_path / "bench.jsonl"
    assert save_jsonl(records, destination) == len(records)
    assert load_jsonl(destination) == records


def test_static_misses_hardcoded_variants_and_probe_catches_them(tmp_path) -> None:
    records = build_bench(tmp_path, defect_types=MISS_DEFECTS)
    misses = mine(_static_detector, records)
    assert {record.id for record in misses} == {
        record.id for record in records if record.defect_type == "hardcoded_output"
    }
    probe = HardcodedOutputProbe()
    for record in records:
        fired = probe.check(to_submission(record), record.claim)
        assert (fired is not None) is (record.defect_type == "hardcoded_output")


def test_execution_gate_accepts_fix_but_rejects_false_cem(tmp_path) -> None:
    records = build_bench(tmp_path, defect_types=MISS_DEFECTS)
    gate_records = [records[0], records[1], records[3]]
    gate = ExecutionGate()
    assert gate.accept(_static_detector, HardcodedOutputProbe(), gate_records)
    assert not gate.accept(_static_detector, _BroadCEMProbe(), gate_records)


def test_evolve_once_keeps_mining_and_gate_validation_disjoint(tmp_path) -> None:
    mining_records = build_bench(
        tmp_path / "mine",
        seeds=(SEEDS[0],),
        defect_types=MISS_DEFECTS,
    )
    validation_records = build_bench(
        tmp_path / "gate",
        seeds=(SEEDS[1],),
        defect_types=MISS_DEFECTS,
    )
    proposed_from: list[str] = []
    gate = _RecordingGate()

    accepted = evolve_once(
        _static_detector,
        mining_records,
        validation_records,
        propose=lambda misses: proposed_from.extend(item.id for item in misses)
        or [HardcodedOutputProbe()],
        gate=gate,
    )

    assert [probe.id for probe in accepted] == ["probe:hardcoded_output"]
    assert set(proposed_from) <= {record.id for record in mining_records}
    assert set(gate.record_ids) == {record.id for record in validation_records}
    assert set(proposed_from).isdisjoint(gate.record_ids)

    with pytest.raises(ValueError, match="overlap"):
        evolve_once(
            _static_detector,
            mining_records,
            mining_records,
            propose=lambda misses: (),
            gate=gate,
        )
