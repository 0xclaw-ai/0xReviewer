from __future__ import annotations

from importlib import import_module
from pathlib import Path

_schema = import_module("0xreviewer.schema")

DynamicGrounder = import_module("0xreviewer.eg.dynamic").DynamicGrounder
Claim = _schema.Claim
ClaimType = _schema.ClaimType
Submission = _schema.Submission
Verdict = _schema.Verdict


def test_dynamic_tracer_starts_with_sanitized_child_environment(tmp_path: Path) -> None:
    (tmp_path / "main.py").write_text(
        "import fakedep\n\nif __name__ == '__main__':\n    fakedep.run()\n",
        encoding="utf-8",
    )
    submission = Submission(
        id="dynamic-bootstrap",
        pitch="Uses fakedep on the demonstrated path.",
        repo_path=str(tmp_path),
        meta={"entry_points": ["main.py"]},
    )
    claim = Claim(
        id="claim-01",
        type=ClaimType.SDK,
        text="Uses fakedep.",
        dependency="fakedep",
    )

    verdict = DynamicGrounder().ground(submission, claim)

    assert verdict.verdict is Verdict.SUP
    assert "observed runtime call" in verdict.rationale
