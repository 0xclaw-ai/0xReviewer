"""Offline check of the eight-record construction-known fixture set.

The base verifier is correct on 6 of 8 records; the admitted contribution probe
raises this to 8 of 8 without a new false mismatch, an overbroad probe is rejected,
and the local dynamic grounder separates honest, absent and hardcoded-output
fixtures. No model, network or installed dependency is needed.

    python -m experiments.offline_demo
"""

from __future__ import annotations

import argparse
from importlib import import_module
from pathlib import Path
import tempfile

_dataset = import_module("0xreviewer.bench.dataset")
_loop = import_module("0xreviewer.evolve.loop")
_schema = import_module("0xreviewer.schema")

SEEDS = _dataset.SEEDS
BenchRecord = _dataset.BenchRecord
build_bench = _dataset.build_bench
to_submission = _dataset.to_submission
DEFECTS = import_module("0xreviewer.bench.inject").DEFECTS
DynamicGrounder = import_module("0xreviewer.eg.dynamic").DynamicGrounder
ExecutionGate = _loop.ExecutionGate
evolve_once = _loop.evolve_once
HardcodedOutputProbe = import_module("0xreviewer.evolve.probe").HardcodedOutputProbe
verify_claim = import_module("0xreviewer.reviewer").verify_claim
Claim = _schema.Claim
ClaimVerdict = _schema.ClaimVerdict
Submission = _schema.Submission
Verdict = _schema.Verdict


def _static_detector(submission: Submission, claim: Claim) -> Verdict:
    return verify_claim(submission, claim).verdict.verdict


class _OverbroadProbe:
    id = "probe:overbroad"

    def check(self, submission: Submission, claim: Claim) -> ClaimVerdict:
        del submission
        return ClaimVerdict(claim_id=claim.id, verdict=Verdict.CEM, rung="demo")


def _combined_verdict(record: BenchRecord, probe: HardcodedOutputProbe) -> Verdict:
    submission = to_submission(record)
    fired = probe.check(submission, record.claim)
    return fired.verdict if fired is not None else _static_detector(submission, record.claim)


def _accuracy(records: list[BenchRecord], predictions: list[Verdict]) -> int:
    return sum(prediction is record.gold for record, prediction in zip(records, predictions))


def run() -> dict[str, object]:
    """Build the fixtures in a temporary directory and return the outcomes."""
    with tempfile.TemporaryDirectory(prefix="0xreviewer-demo-") as tmp:
        records = build_bench(Path(tmp) / "fixtures", defect_types=DEFECTS)
        base = [_static_detector(to_submission(item), item.claim) for item in records]
        probe = HardcodedOutputProbe()
        combined = [_combined_verdict(item, probe) for item in records]
        base_correct = _accuracy(records, base)
        combined_correct = _accuracy(records, combined)
        new_false_cem = sum(
            item.gold is Verdict.SUP
            and after is Verdict.CEM
            and before is not Verdict.CEM
            for item, before, after in zip(records, base, combined)
        )
        assert (len(records), base_correct, combined_correct, new_false_cem) == (8, 6, 8, 0)

        mining = [item for item in records if item.id.startswith(f"{SEEDS[0].name}__")]
        validation = [item for item in records if item.id.startswith(f"{SEEDS[1].name}__")]
        accepted = evolve_once(
            _static_detector,
            mining,
            validation,
            propose=lambda misses: [probe] if misses else [],
            gate=ExecutionGate(),
        )
        assert [item.id for item in accepted] == ["probe:hardcoded_output"]
        assert not ExecutionGate().accept(_static_detector, _OverbroadProbe(), validation)

        selected = {
            item.defect_type: item
            for item in records
            if item.id.startswith(f"{SEEDS[0].name}__")
        }
        dynamic = {
            defect: DynamicGrounder().ground(
                to_submission(selected[defect]), selected[defect].claim
            ).verdict
            for defect in ("honest", "absent", "hardcoded_output")
        }
        assert dynamic == {
            "honest": Verdict.SUP,
            "absent": Verdict.CEM,
            "hardcoded_output": Verdict.SUP,
        }

        return {
            "fixtures": len(records),
            "base_correct": base_correct,
            "combined_correct": combined_correct,
            "new_false_cem": new_false_cem,
            "admitted_probes": [item.id for item in accepted],
            "overbroad_probe_rejected": True,
            "dynamic": {defect: verdict.value for defect, verdict in dynamic.items()},
        }


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    result = run()
    total = result["fixtures"]
    print(f"construction-known fixtures: {total}")
    print(f"base detector: {result['base_correct']}/{total}")
    print(f"detector plus admitted probe: {result['combined_correct']}/{total}")
    print(f"new false CEM: {result['new_false_cem']}")
    print("overbroad probe: rejected")
    dynamic = ", ".join(f"{name} -> {verdict}" for name, verdict in result["dynamic"].items())
    print(f"dynamic grounder: {dynamic}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
