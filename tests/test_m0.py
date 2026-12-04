"""M0 foundation tests: schema round-trip, verdict parsing, and a 5-item harness run.

Proves the M0 definition-of-done (one baseline over 5 items -> valid schema rows) offline,
using the deterministic FakeBackend (no network, no API key).
"""

from __future__ import annotations

from importlib import import_module

_text_llm = import_module("0xreviewer.baselines.text_llm")
_runner = import_module("0xreviewer.harness.runner")
_schema = import_module("0xreviewer.schema")

TextLLMJudge = _text_llm.TextLLMJudge
parse_verdict = _text_llm.parse_verdict
FakeBackend = import_module("0xreviewer.harness.backends").FakeBackend
run = _runner.run
write_jsonl = _runner.write_jsonl
Claim = _schema.Claim
ClaimType = _schema.ClaimType
Evidence = _schema.Evidence
EvidenceKind = _schema.EvidenceKind
ResultRow = _schema.ResultRow
Submission = _schema.Submission
Verdict = _schema.Verdict


def _fixture_submissions() -> list[Submission]:
    subs: list[Submission] = []
    for i in range(5):
        dep = f"dep{i}"
        subs.append(
            Submission(
                id=f"s{i}",
                pitch=f"our project uses {dep} to win the prize",
                readme="",
                claims=(
                    Claim(id=f"s{i}-c0", type=ClaimType.SDK, dependency=dep, text=f"uses {dep}"),
                ),
            )
        )
    return subs


def test_schema_jsonl_roundtrip() -> None:
    row = ResultRow(
        submission_id="s0",
        claim_id="s0-c0",
        judge_id="t1_text_llm",
        backbone_id="fake:deterministic",
        prompt_hash="abc123",
        verdict=Verdict.CEM,
        rung="text",
        evidence=(Evidence(kind=EvidenceKind.TEXT, pointer="pitch+readme"),),
    )
    restored = ResultRow.from_jsonl(row.to_jsonl())
    assert restored == row
    assert restored.verdict is Verdict.CEM


def test_parse_verdict() -> None:
    assert parse_verdict("CEM\nreason: the import is dead") is Verdict.CEM
    assert parse_verdict("the answer is SUP because it runs") is Verdict.SUP
    assert parse_verdict("part / mixed") is Verdict.PART
    assert parse_verdict("no verdict token here") is Verdict.INC
    assert parse_verdict("Not supported. CEM: the import is dead.") is Verdict.CEM


def test_runner_emits_valid_rows(tmp_path) -> None:
    # Deterministic script: dep0 looks wired, everything else is a mismatch.
    script = lambda prompt: "SUP\nreason" if "dep0" in prompt else "CEM\nreason"  # noqa: E731
    judge = TextLLMJudge(FakeBackend(script))

    rows = list(run(judge, _fixture_submissions()))

    assert len(rows) == 5
    assert rows[0].verdict is Verdict.SUP
    assert all(r.verdict is Verdict.CEM for r in rows[1:])
    assert all(r.judge_id == "t1_text_llm" for r in rows)
    assert all(r.backbone_id == "fake:deterministic" for r in rows)
    assert all(r.rung == "text" for r in rows)

    out = tmp_path / "run.jsonl"
    n = write_jsonl(rows, out)
    assert n == 5
    lines = out.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 5
    assert ResultRow.from_jsonl(lines[0]).verdict is Verdict.SUP
