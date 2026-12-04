"""Run a baseline over submissions and emit ResultRow JSONL under one pinned backbone."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Iterator
from pathlib import Path

from ..baselines.base import Baseline
from ..schema import ResultRow, Submission


def _prompt_hash(judge: Baseline) -> str:
    template = judge.prompt_template or judge.id
    return hashlib.sha256(template.encode("utf-8")).hexdigest()[:12]


def run(judge: Baseline, submissions: Iterable[Submission]) -> Iterator[ResultRow]:
    """Yield one ResultRow per (submission, claim). Deterministic order = input order."""
    ph = _prompt_hash(judge)
    backbone_id = judge.backbone_id
    for sub in submissions:
        for claim in sub.claims:
            cv = judge.judge(sub, claim)
            yield ResultRow(
                submission_id=sub.id,
                claim_id=claim.id,
                judge_id=judge.id,
                backbone_id=backbone_id,
                prompt_hash=ph,
                verdict=cv.verdict,
                rung=cv.rung,
                evidence=cv.evidence,
                rationale=cv.rationale,
            )


def write_jsonl(rows: Iterable[ResultRow], path: str | Path) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(row.to_jsonl() + "\n")
            n += 1
    return n
