"""Cross-project fixtures for the deterministic evidence-completeness gate."""

from __future__ import annotations

from importlib import import_module

_evidence_completeness = import_module("0xreviewer.eg.evidence_completeness")

CompletenessStatus = _evidence_completeness.CompletenessStatus
EvidenceScope = _evidence_completeness.EvidenceScope
inspect_python_evidence = _evidence_completeness.inspect_python_evidence


def test_callable_target_must_exist_in_parseable_source() -> None:
    result = inspect_python_evidence(
        "# generated artifact contains no target\n",
        "render_report",
    )

    assert result.status is CompletenessStatus.TARGET_MISSING
    assert result.complete is False


def test_callable_target_must_bind_unambiguously() -> None:
    source = (
        "class JsonRenderer:\n"
        "    def render(self):\n"
        "        return '{}'\n\n"
        "class HtmlRenderer:\n"
        "    def render(self):\n"
        "        return '<p />'\n"
    )

    ambiguous = inspect_python_evidence(source, "render")
    qualified = inspect_python_evidence(source, "JsonRenderer.render")

    assert ambiguous.status is CompletenessStatus.TARGET_AMBIGUOUS
    assert qualified.status is CompletenessStatus.COMPLETE
    assert qualified.pointer == "main.py:2"


def test_recovered_callable_is_complete_with_or_without_invocation() -> None:
    without_call = inspect_python_evidence(
        "def transform(value):\n    return value\n",
        "transform",
    )
    with_call = inspect_python_evidence(
        "def transform(value):\n    return codec.encode(value)\n",
        "transform",
    )

    assert without_call.complete is True
    assert with_call.complete is True


def test_syntax_failure_never_authorizes_negative_evidence() -> None:
    result = inspect_python_evidence("def transform(:\n    pass\n", "transform")

    assert result.status is CompletenessStatus.SOURCE_UNPARSABLE


def test_module_scope_must_be_explicit_and_nonempty() -> None:
    inferred = inspect_python_evidence("client.run()\n", "recorded task trajectory")
    empty = inspect_python_evidence(
        "# unavailable trajectory\n",
        "recorded task trajectory",
        scope=EvidenceScope.MODULE,
    )
    complete = inspect_python_evidence(
        "client.run()\n",
        "recorded task trajectory",
        scope="module",
    )

    assert inferred.status is CompletenessStatus.SCOPE_UNSUPPORTED
    assert empty.status is CompletenessStatus.MODULE_EMPTY
    assert complete.status is CompletenessStatus.COMPLETE
