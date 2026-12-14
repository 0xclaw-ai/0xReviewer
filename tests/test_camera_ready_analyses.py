"""Release checks: the camera-ready analyses, the label-free Final-151 records and reproduction."""

from __future__ import annotations

import ast
from importlib import import_module
import json
import math
from pathlib import Path

import pytest

from experiments import inert_dependency, reproduce, scalpel_ecg

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "data" / "frozen" / "final-eval-v2"
verify_manifest = import_module("0xreviewer.harness.final_prediction_manifest").verify_manifest
ANNOTATION_FIELDS = {
    "label",
    "gold",
    "verdict",
    "human_verdict",
    "final_verdict",
    "disclosure",
    "human_disclosure",
    "mismatch_type",
    "annotator_id",
    "notes",
}


# -- Scalpel + ECG: the gate may only abstain ----------------------------------------------------
def test_abstention_never_adds_support_or_mismatch():
    for verdict in ("sup", "cem", "part", "inc"):
        for complete in (False, True):
            for accounted in (False, True):
                changed = scalpel_ecg.changed_verdict(verdict, complete, accounted, conservative=True)
                assert changed in (verdict, "inc")


def test_unrepresented_call_fails_closed():
    region = ast.parse("def entry():\n    other.call()\n    dep.call()\n").body[0]
    result = scalpel_ecg.call_accounting(region, ["dep.call"])
    assert not result["all_calls_accounted_for"]
    assert result["unresolved"] == [{"name": "other.call", "line": 2}]
    assert scalpel_ecg.call_accounting(region, ["other.call", "dep.call"])[
        "all_calls_accounted_for"
    ]


def test_indirect_call_is_unknown_and_empty_region_is_accounted():
    region = ast.parse("def entry():\n    factory()()\n").body[0]
    assert not scalpel_ecg.call_accounting(region, ["factory"])["all_calls_accounted_for"]
    empty = ast.parse("def entry():\n    return 0\n").body[0]
    assert scalpel_ecg.call_accounting(empty, [])["all_calls_accounted_for"]


def test_region_excludes_siblings_and_rejects_an_ambiguous_anchor():
    source = "def unused():\n    dep.call()\ndef entry():\n    return 0\n"
    region = scalpel_ecg.bound_region(source, "entry", "callable")
    assert scalpel_ecg.call_accounting(region, [])["call_count"] == 0
    ambiguous = "class A:\n    def entry(self): pass\nclass B:\n    def entry(self): pass\n"
    with pytest.raises(ValueError):
        scalpel_ecg.bound_region(ambiguous, "entry", "callable")


def test_scalpel_ecg_sources_and_seal_verify():
    scalpel_ecg.verify_sources()
    receipt, rows = scalpel_ecg.verify_seal()
    assert receipt["gold_loaded"] is False
    assert set(rows) == set(scalpel_ecg.METHODS)


# -- Inert dependencies: fixtures regenerate byte for byte from the frozen protocol -------------
@pytest.mark.parametrize("version", ["v1", "v2"])
def test_inert_fixtures_match_the_frozen_protocol(version, tmp_path):
    cases = inert_dependency.freeze(version, tmp_path)
    assert len(cases) == 24
    assert {case["label"] for case in cases} == {"sup", "cem", "inc"}


# -- Final-151 prediction records ------------------------------------------------------------------
def test_final151_records_are_label_free_and_committed():
    receipt = verify_manifest(
        manifest_path=FINAL / "prediction_records.jsonl",
        receipt_path=FINAL / "prediction_records.jsonl.receipt.json",
    )
    rows = [
        json.loads(line)
        for line in (FINAL / "prediction_records.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert receipt["row_count"] == len(rows) == 151
    assert len({row["claim"]["id"] for row in rows}) == 151
    for row in rows:
        assert not ANNOTATION_FIELDS & (set(row) | set(row["claim"]))


# -- Reproduction --------------------------------------------------------------------------------
def test_paper_numbers_are_well_formed():
    def no_duplicates(pairs):
        keys = [key for key, _ in pairs]
        assert len(keys) == len(set(keys)), "duplicate key in paper_numbers.json"
        return dict(pairs)

    expected = json.loads(
        reproduce.EXPECTED.read_text(encoding="utf-8"), object_pairs_hook=no_duplicates
    )
    assert set(expected) == set(reproduce.SECTIONS)
    for section in expected.values():
        for spec in section.values():
            assert set(spec) == {"paper", "where"} and spec["paper"] and spec["where"]


def test_quick_reproduction_matches_the_paper(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(reproduce, "SCRATCH", tmp_path)
    assert reproduce.main(["--quick"]) == 0, capsys.readouterr().out
    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    statuses = {row["status"] for row in report["comparison"]}
    assert statuses <= {"ok", "skipped"}


def test_sealed_score_check_ignores_only_float_rounding_noise():
    sealed = {"n": 151, "sha256": "ab", "ci": {"low": 0.25, "high": [0.5, None]}}
    noisy = {**sealed, "ci": {"low": math.nextafter(0.25, 1.0), "high": [0.5, None]}}
    assert reproduce.same_scores(noisy, sealed)
    assert not reproduce.same_scores({**noisy, "n": 150}, sealed)
    assert not reproduce.same_scores({**noisy, "sha256": "ac"}, sealed)
    shifted = {**noisy, "ci": {"low": 0.25 + 1e-9, "high": [0.5, None]}}
    assert not reproduce.same_scores(shifted, sealed)
    assert not reproduce.same_scores({**noisy, "ci": {"low": 0.25, "high": [0.5, 0.0]}}, sealed)
    assert not reproduce.same_scores({**noisy, "extra": 1}, sealed)


def test_final151_sealed_checks_survive_a_last_bit_change_in_the_normal_quantile(
    tmp_path, monkeypatch
):
    # NormalDist().inv_cdf(0.975) is not bit-identical across platforms and builds.
    credible_metrics = import_module("0xreviewer.harness.credible_metrics")

    def intervals():
        return [credible_metrics.wilson_interval(k, 151) for k in range(152)]

    before = intervals()

    class LastBitOff(credible_metrics.NormalDist):
        def inv_cdf(self, p):
            return math.nextafter(super().inv_cdf(p), math.inf)

    monkeypatch.setattr(credible_metrics, "NormalDist", LastBitOff)
    monkeypatch.setattr(reproduce, "SCRATCH", tmp_path)
    assert intervals() != before  # which bounds move depends on the platform's quantile
    computed = reproduce.section_final151(quick=True)
    checks = {key: value for key, value in computed.items() if key.endswith("matches_sealed")}
    assert len(checks) == 4 and set(checks.values()) == {"yes"}
