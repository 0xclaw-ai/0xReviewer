"""M4 tests: controlled CEM injection + HackReview-Bench build, checked against the grounder.

The key property: on the constructed split the static grounder must recover every gold label
(honest -> SUP, injected -> CEM). This is what makes the split usable as evolve fuel and as a
labeled recall test.
"""

from __future__ import annotations

import ast
from importlib import import_module

import pytest

_dataset = import_module("0xreviewer.bench.dataset")

SEEDS = _dataset.SEEDS
build_bench = _dataset.build_bench
load_jsonl = _dataset.load_jsonl
save_jsonl = _dataset.save_jsonl
to_submission = _dataset.to_submission
inject = import_module("0xreviewer.bench.inject").inject
StaticGrounder = import_module("0xreviewer.eg.static").StaticGrounder
Verdict = import_module("0xreviewer.schema").Verdict


def test_build_bench_grounder_matches_every_gold(tmp_path) -> None:
    records = build_bench(tmp_path)
    assert len(records) == len(SEEDS) * 3  # honest + 2 defects per seed
    grounder = StaticGrounder()
    for record in records:
        sub = to_submission(record)
        assert grounder.ground(sub, sub.claims[0]).verdict is record.gold, record.id


def test_injected_source_is_valid_python() -> None:
    for seed in SEEDS:
        for defect in ("dead_import", "absent"):
            for content in inject(seed.files, seed.dep, defect).values():
                ast.parse(content)  # raises if injection produced invalid source


def test_defects_differ_on_the_import_line() -> None:
    seed = SEEDS[0]  # flat_app
    dead = inject(seed.files, seed.dep, "dead_import")["main.py"]
    absent = inject(seed.files, seed.dep, "absent")["main.py"]
    assert "import fakedep" in dead        # dead-import keeps the import
    assert "import fakedep" not in absent  # absent removes it
    assert "fakedep.run" not in dead       # the call is neutralized in both
    assert "fakedep.run" not in absent


def test_bench_jsonl_roundtrip(tmp_path) -> None:
    records = build_bench(tmp_path)
    path = tmp_path / "bench.jsonl"
    n = save_jsonl(records, path)
    loaded = load_jsonl(path)
    assert n == len(records) == len(loaded)
    assert loaded[0] == records[0]
    assert {r.gold for r in loaded} == {Verdict.SUP, Verdict.CEM}


# --- guards: injection must fail loudly, never silently mislabel (bench-review findings) ---

def test_dead_import_on_star_import_raises() -> None:
    # a star import's use is not statically neutralizable, so dead_import cannot be constructed
    with pytest.raises(ValueError):
        inject({"main.py": "from dep import *\n\ndef go():\n    return run()\n"}, "dep", "dead_import")


def test_dead_import_with_no_use_raises() -> None:
    # dep is not imported here, so there is nothing to neutralize -> loud, not a silent mislabel
    with pytest.raises(ValueError):
        inject({"main.py": "import other\n\ndef go():\n    return other.run()\n"}, "dep", "dead_import")


def test_injection_rejects_unparseable_output() -> None:
    # a match-class pattern cannot hold a constant; the re-parse guard must catch it
    src = "import dep\n\ndef go(v):\n    match v:\n        case dep.P():\n            return 1\n"
    with pytest.raises(ValueError):
        inject({"main.py": src}, "dep", "dead_import")


def test_absent_survives_star_import() -> None:
    # absent works with a star import: the import is dropped -> CEM by construction
    out = inject({"main.py": "from dep import *\n\ndef go():\n    return run()\n"}, "dep", "absent")
    assert "from dep import" not in out["main.py"]


# --- hardcoded_output: the hard defect the static rung MISSES (M5 evolve target) ---

def test_hardcoded_output_keeps_call_and_fakes_result() -> None:
    out = inject(SEEDS[0].files, "fakedep", "hardcoded_output")
    assert "fakedep.run" in out["main.py"]        # call kept -> static still sees SUP
    assert "__cem_hardcoded__" in out["main.py"]  # but the returned value is faked


def test_hardcoded_output_is_missed_by_static_grounder(tmp_path) -> None:
    MISS_DEFECTS = import_module("0xreviewer.bench.inject").MISS_DEFECTS

    records = build_bench(tmp_path, defect_types=MISS_DEFECTS)
    hard = [r for r in records if r.defect_type == "hardcoded_output"]
    assert hard
    grounder = StaticGrounder()
    for record in hard:
        assert record.gold is Verdict.CEM  # true label
        sub = to_submission(record)
        assert grounder.ground(sub, sub.claims[0]).verdict is Verdict.SUP  # MISS: static says SUP


def test_hardcoded_output_with_no_result_raises() -> None:
    # dep is only called for side effect, its result is never returned/assigned -> cannot hardcode
    with pytest.raises(ValueError):
        inject({"main.py": "import dep\n\ndef go():\n    dep.run()\n"}, "dep", "hardcoded_output")
