from __future__ import annotations

import pytest

from benchmark.common import (
    build_deveval_function,
    calls_dependency,
    repoexec_reference_dependencies,
    sanitize_text,
    validate_label_free,
)
from benchmark.run import _run_0xreviewer
from benchmark.score import _exact_mcnemar, _macro_f1, _wilson


def test_calls_dependency_matches_qualified_and_unqualified_calls() -> None:
    assert calls_dependency("def target():\n    return client.fetch()\n", "client.fetch") is True
    assert calls_dependency("def target():\n    return fetch()\n", "pkg.fetch") is True
    assert calls_dependency("def target():\n    return client.other()\n", "client.fetch") is False
    assert calls_dependency("def target(:\n    pass\n", "client.fetch") is None


def test_repoexec_reference_dependency_comes_from_supplied_context() -> None:
    prompt = "from service import fetch\n\ndef helper():\n    return 1\n"
    reference = "def target():\n    return fetch() + helper()\n"
    assert repoexec_reference_dependencies(prompt, reference, "target") == ("fetch", "helper")


def test_deveval_completion_is_built_under_signature() -> None:
    source = build_deveval_function(
        "def target(value: int) -> int:\n",
        "return helper(value)",
        "target",
    )
    assert source == "def target(value: int) -> int:\n    return helper(value)\n"


def test_secret_sanitizer_preserves_code_but_removes_credentials() -> None:
    source = 'api_key = "sk-abcdefghijklmnop123456"\nresult = client.run()\n'
    sanitized = sanitize_text(source)
    assert "sk-abcdefghijklmnop123456" not in sanitized
    assert "client.run()" in sanitized


def test_label_free_validation_is_recursive() -> None:
    validate_label_free({"claim": {"text": "uses x"}, "meta": [{"split": "dev"}]})
    with pytest.raises(ValueError, match="forbidden fields"):
        validate_label_free({"submission": {"meta": {"gold": "cem"}}})


def test_wilson_and_exact_mcnemar_small_sample_behavior() -> None:
    low, high = _wilson(4, 4)
    assert 0 < low < 1
    assert high == pytest.approx(1.0)
    assert _exact_mcnemar(0, 4) == pytest.approx(0.125)
    assert _exact_mcnemar(0, 0) == 1.0


def test_macro_f1_uses_only_predeclared_scope_gold_classes() -> None:
    confusion = {
        "sup": {"sup": 1, "cem": 1, "part": 0, "inc": 0},
        "cem": {"sup": 0, "cem": 2, "part": 0, "inc": 0},
        "part": {"sup": 0, "cem": 0, "part": 0, "inc": 0},
        "inc": {"sup": 0, "cem": 0, "part": 0, "inc": 0},
    }
    # SUP F1=2/3, CEM F1=4/5; absent schema classes are not injected.
    assert _macro_f1(confusion, ["sup", "cem"]) == pytest.approx((2 / 3 + 4 / 5) / 2)


def _atomic_input(tmp_path, source: str, *, anchor: str, protected: bool = False) -> dict:
    (tmp_path / "main.py").write_text(source, encoding="utf-8")
    claim = {
        "id": "case-c0",
        "type": "sdk",
        "dependency": "service.fetch",
        "text": "The candidate invokes service.fetch on the demonstrated path.",
        "demo_anchor": anchor,
    }
    return {
        "case_id": "case",
        "benchmark": "fixture",
        "cluster_id": "cluster",
        "input_sha256": "fixture-input",
        "protected_source": protected,
        "claim": claim,
        "submission": {
            "id": "case",
            "pitch": "",
            "readme": "",
            "repo_path": str(tmp_path),
            "claims": [claim],
            "meta": {
                "entry_points": ["main.py"],
                "repo_status": "complete_candidate_artifact",
            },
        },
    }


def test_atomic_reviewer_fails_closed_when_target_was_not_recovered(tmp_path) -> None:
    value = _atomic_input(
        tmp_path,
        "# generated artifact has no callable\n",
        anchor="target",
    )

    row = _run_0xreviewer(value, "method-hash")

    assert row["verdict"] == "inc"
    assert row["reason_code"] == "evidence_completeness_target_missing"


def test_atomic_reviewer_allows_cem_only_for_a_bound_target(tmp_path) -> None:
    value = _atomic_input(
        tmp_path,
        "def target(value):\n    return value\n",
        anchor="target",
    )

    row = _run_0xreviewer(value, "method-hash")

    assert row["verdict"] == "cem"
    assert row["reason_code"] == "complete_bound_target_lacks_deterministic_invocation"


def test_atomic_reviewer_accepts_explicit_whole_module_scope(tmp_path) -> None:
    value = _atomic_input(
        tmp_path,
        "result = service.fetch()\n",
        anchor="recorded task trajectory",
        protected=True,
    )

    row = _run_0xreviewer(value, "method-hash")

    assert row["verdict"] == "sup"
