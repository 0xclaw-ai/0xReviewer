from __future__ import annotations

from pathlib import Path

from benchmark.checker_common import (
    dependency_matches,
    prediction_row,
    python_calls,
    synthesise_analysis_source,
)
from benchmark.checker_score import _metrics
from benchmark.r2e_repoexec_run import _extract_codeblock, _module_source


def test_dependency_match_is_suffix_aware_but_not_substring() -> None:
    assert dependency_matches("apis.venmo.like_transaction", "venmo.like_transaction")
    assert dependency_matches("rest_framework.exceptions.ParseError", "ParseError")
    assert not dependency_matches("notlike_transaction", "like_transaction")


def test_python_calls_can_bind_anchor() -> None:
    calls, bound = python_calls(
        "def target(x):\n    return dependency.call(x)\n\ndef other():\n    return nope()\n",
        "target",
    )
    assert bound is True
    assert calls == {"dependency.call"}


def test_synthesise_source_replaces_context_target_stub(tmp_path: Path) -> None:
    (tmp_path / "main.py").write_text(
        "def target(x):\n    return helper(x)\n", encoding="utf-8"
    )
    (tmp_path / "context.txt").write_text(
        "from library import helper\n\ndef target(x):\n", encoding="utf-8"
    )
    source = synthesise_analysis_source(tmp_path, "target")
    assert source.count("def target") == 1
    assert "from library import helper" in source


def test_prediction_row_keeps_na_distinct_from_inc() -> None:
    row = prediction_row(
        case={"case_id": "c1", "benchmark": "demo"},
        method="tool",
        verdict="n/a",
        reason="not_applicable",
        receipt={},
    )
    assert row["verdict"] == "n/a"


def test_metrics_keep_abstentions_in_denominator() -> None:
    metrics = _metrics(
        {"a": "sup", "b": "cem", "c": "inc"},
        {"a": "sup", "b": "n/a", "c": "inc"},
    )
    assert metrics["exact_correct"] == 2
    assert metrics["exact_accuracy"] == 2 / 3
    assert metrics["coverage"] == 1 / 3


def test_r2e_parser_matches_upstream_first_code_block() -> None:
    assert _extract_codeblock("text\n```python\nprint(1)\n```\nmore") == "print(1)"


def test_r2e_module_loads_original_globals_before_two_functions() -> None:
    item = {
        "entry_point": "target",
        "module": "package.module",
        "solution": "def target(value):\n    return helper(value)\n",
    }
    module = _module_source(item, "def target(value):\n    return value\n")
    assert module is not None
    assert "_importlib.import_module('package.module')" in module
    assert "def reference_target" in module
    assert "def target" in module
