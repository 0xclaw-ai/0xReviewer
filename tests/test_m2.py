"""M2 tests: static reachability grounder + the standalone linter baseline through the harness.

Fixtures under tests/fixtures/ are tiny repos with known labels for the dependency 'fakedep':
  real_call  -> SUP (imported and called on the entry path)
  dead_import -> CEM (imported, never used)
  absent      -> CEM (never imported)
  off_path    -> CEM (used only in a module not reachable from the entry point)
"""

from __future__ import annotations

from importlib import import_module
from pathlib import Path

_schema = import_module("0xreviewer.schema")

StaticLinterBaseline = import_module("0xreviewer.baselines.static_linter").StaticLinterBaseline
StaticGrounder = import_module("0xreviewer.eg.static").StaticGrounder
run = import_module("0xreviewer.harness.runner").run
Claim = _schema.Claim
ClaimType = _schema.ClaimType
Submission = _schema.Submission
Verdict = _schema.Verdict

FIXTURES = Path(__file__).parent / "fixtures"


def _submission(case: str) -> Submission:
    return Submission(
        id=case,
        repo_path=str(FIXTURES / case),
        claims=(
            Claim(id=f"{case}-c0", type=ClaimType.SDK, dependency="fakedep", text="uses fakedep"),
        ),
        meta={"entry_points": ["main.py"]},
    )


def _verdict(case: str) -> Verdict:
    sub = _submission(case)
    return StaticGrounder().ground(sub, sub.claims[0]).verdict


def test_real_call_is_sup() -> None:
    assert _verdict("real_call") is Verdict.SUP


def test_dead_import_is_cem() -> None:
    assert _verdict("dead_import") is Verdict.CEM


def test_absent_is_cem() -> None:
    assert _verdict("absent") is Verdict.CEM


def test_off_path_is_cem() -> None:
    assert _verdict("off_path") is Verdict.CEM


def test_evidence_has_file_line_for_sup() -> None:
    sub = _submission("real_call")
    verdict = StaticGrounder().ground(sub, sub.claims[0])
    assert verdict.evidence
    assert ":" in verdict.evidence[0].pointer  # file:line


def test_static_baseline_through_harness() -> None:
    judge = StaticLinterBaseline()
    rows = list(run(judge, [_submission("real_call"), _submission("dead_import")]))
    assert len(rows) == 2
    assert rows[0].verdict is Verdict.SUP
    assert rows[1].verdict is Verdict.CEM
    assert all(r.judge_id == "static_linter" for r in rows)
    assert all(r.backbone_id == "static:ast" for r in rows)


def test_static_baseline_abstains_when_dependency_candidate_is_ambiguous(tmp_path) -> None:
    sub = _repo(tmp_path, {"main.py": "print('no provider import')\n"})
    claim = sub.claims[0].model_copy(update={"dependency": "OpenAI + Anthropic"})

    verdict = StaticLinterBaseline().judge(sub, claim)

    assert verdict.verdict is Verdict.INC
    assert "ambiguous claim" in (verdict.rationale or "")


# --- regression tests for the M2 hardening pass (code-review findings) ---


def _repo(tmp_path, files: dict[str, str], entry: str = "main.py") -> Submission:
    for rel, content in files.items():
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    return Submission(
        id="t",
        repo_path=str(tmp_path),
        claims=(Claim(id="c", type=ClaimType.SDK, dependency="fakedep", text="uses fakedep"),),
        meta={"entry_points": [entry]},
    )


def _ground(sub: Submission) -> Verdict:
    return StaticGrounder().ground(sub, sub.claims[0]).verdict


def test_relative_import_reachable_is_sup(tmp_path) -> None:
    sub = _repo(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/main.py": "from .worker import run\n\n\ndef go():\n    run()\n",
            "pkg/worker.py": "import fakedep\n\n\ndef run():\n    fakedep.go()\n",
        },
        entry="pkg/main.py",
    )
    assert _ground(sub) is Verdict.SUP


def test_from_pkg_import_submodule_is_sup(tmp_path) -> None:
    sub = _repo(
        tmp_path,
        {
            "main.py": "from pkg import worker\n\n\ndef go():\n    worker.go()\n",
            "pkg/worker.py": "import fakedep\n\n\ndef go():\n    fakedep.run()\n",
        },
    )
    assert _ground(sub) is Verdict.SUP


def test_star_import_is_inc(tmp_path) -> None:
    sub = _repo(tmp_path, {"main.py": "from fakedep import *\n\n\ndef go():\n    run()\n"})
    assert _ground(sub) is Verdict.INC


def test_syntax_error_in_user_file_is_inc_not_absent(tmp_path) -> None:
    sub = _repo(
        tmp_path,
        {
            "main.py": "from worker import run\n\n\ndef go():\n    run()\n",
            "worker.py": "import fakedep\n\n\ndef run(:\n    fakedep.go()\n",  # deliberate syntax error
        },
    )
    assert _ground(sub) is Verdict.INC


def test_evidence_deterministic_across_multiple_users(tmp_path) -> None:
    sub = _repo(
        tmp_path,
        {
            "main.py": "import a\nimport b\n\n\ndef go():\n    a.helper()\n    b.helper()\n",
            "a.py": "import fakedep\n\n\ndef helper():\n    fakedep.run()\n",
            "b.py": "import fakedep\n\n\ndef helper():\n    fakedep.run()\n",
        },
    )
    verdict = StaticGrounder().ground(sub, sub.claims[0])
    assert verdict.verdict is Verdict.SUP
    assert verdict.evidence[0].pointer.startswith("a.py")  # sorted-first: deterministic
