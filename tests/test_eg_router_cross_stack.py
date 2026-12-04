"""Independent regression fixtures for semantic, cross-stack EG aggregation."""

from __future__ import annotations

from importlib import import_module

_dependencies = import_module("0xreviewer.baselines.dependencies")
_schema = import_module("0xreviewer.schema")

dependency_candidate_groups = _dependencies.dependency_candidate_groups
dependency_groups_cover_clue = _dependencies.dependency_groups_cover_clue
EGRouterBaseline = import_module("0xreviewer.baselines.eg_router").EGRouterBaseline
Claim = _schema.Claim
ClaimType = _schema.ClaimType
Submission = _schema.Submission
Verdict = _schema.Verdict


def _mixed_submission(tmp_path, *, dependency: str, files: dict[str, str]) -> Submission:
    for rel, content in files.items():
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    claim = Claim(
        id="mixed-c0",
        type=ClaimType.SDK,
        dependency=dependency,
        text=f"uses {dependency}",
    )
    return Submission(
        id="mixed",
        repo_path=str(tmp_path),
        claims=(claim,),
        meta={"entry_points": ["main.py"]},
    )


def test_dependency_clue_splits_into_semantic_atoms() -> None:
    groups = dependency_candidate_groups("OpenAI + Anthropic with LangGraph")

    assert [group.key for group in groups] == ["openai", "anthropic", "langgraph"]
    assert groups[0].python_candidates == ("openai",)
    assert groups[0].js_ts_candidates == ("openai",)


def test_unmapped_composite_components_block_negative_coverage() -> None:
    groups = dependency_candidate_groups("Claims OpenAI API and proprietary ranker")

    assert not dependency_groups_cover_clue(
        "Claims OpenAI API and proprietary ranker", groups
    )


def test_positive_python_evidence_is_not_negated_by_js_absence(tmp_path) -> None:
    submission = _mixed_submission(
        tmp_path,
        dependency="OpenAI",
        files={
            "main.py": "import openai\nopenai.OpenAI()\n",
            "index.js": "console.log('frontend');\n",
        },
    )

    verdict = EGRouterBaseline().judge(submission, submission.claims[0])

    assert verdict.verdict is Verdict.SUP
    assert "cross_stack_atomic" in verdict.evidence[0].detail


def test_mixed_atomic_outcomes_become_part(tmp_path) -> None:
    submission = _mixed_submission(
        tmp_path,
        dependency="OpenAI + Anthropic",
        files={
            "main.py": "import openai\nopenai.OpenAI()\n",
            "index.js": "console.log('frontend');\n",
        },
    )

    verdict = EGRouterBaseline().judge(submission, submission.claims[0])

    assert verdict.verdict is Verdict.PART


def test_all_atoms_need_deterministic_negative_evidence_for_cem(tmp_path) -> None:
    submission = _mixed_submission(
        tmp_path,
        dependency="OpenAI",
        files={
            "main.py": "print('backend without provider')\n",
            "index.js": "console.log('frontend without provider');\n",
        },
    )

    verdict = EGRouterBaseline().judge(submission, submission.claims[0])

    assert verdict.verdict is Verdict.CEM


def test_unmapped_component_downgrades_cross_stack_cem_to_inc(tmp_path) -> None:
    submission = _mixed_submission(
        tmp_path,
        dependency="Claims OpenAI API and proprietary ranker",
        files={
            "main.py": "print('backend without provider')\n",
            "index.js": "console.log('frontend without provider');\n",
        },
    )

    verdict = EGRouterBaseline().judge(submission, submission.claims[0])

    assert verdict.verdict is Verdict.INC


def test_solidity_directory_does_not_hijack_sdk_claim(tmp_path) -> None:
    submission = _mixed_submission(
        tmp_path,
        dependency="OpenAI",
        files={
            "index.js": "import OpenAI from 'openai';\nnew OpenAI();\n",
            "contracts/Token.sol": "pragma solidity ^0.8.20; contract Token {}\n",
        },
    )

    verdict = EGRouterBaseline().judge(submission, submission.claims[0])

    assert verdict.verdict is Verdict.SUP
    assert "js_ts_static" in verdict.evidence[0].detail
