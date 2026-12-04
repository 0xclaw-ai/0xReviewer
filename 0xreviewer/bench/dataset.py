"""Small deterministic HackReview-Bench fixtures with construction-known gold."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from .inject import STATIC_DEFECTS, inject
from ..schema import Claim, ClaimType, Submission, Verdict


@dataclass
class Seed:
    name: str
    dep: str
    entry_points: tuple[str, ...]
    files: dict[str, str]


class BenchRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    defect_type: str
    repo_path: str
    entry_points: tuple[str, ...]
    claim: Claim
    gold: Verdict

    def to_jsonl(self) -> str:
        return self.model_dump_json()

    @classmethod
    def from_jsonl(cls, line: str) -> BenchRecord:
        return cls.model_validate_json(line)


def to_submission(record: BenchRecord) -> Submission:
    return Submission(
        id=record.id,
        repo_path=record.repo_path,
        claims=(record.claim,),
        meta={
            "entry_points": list(record.entry_points),
            "evidence_scope": "module",
        },
    )


_FLAT_MAIN = '''\
import fakedep


def go():
    return fakedep.run()


if __name__ == "__main__":
    go()
'''

_PKG_MAIN = '''\
from .worker import run


def go():
    return run()


if __name__ == "__main__":
    go()
'''

_PKG_WORKER = '''\
import fakedep


def run():
    return fakedep.go()
'''

SEEDS: tuple[Seed, ...] = (
    Seed(
        name="flat_app",
        dep="fakedep",
        entry_points=("main.py",),
        files={"main.py": _FLAT_MAIN},
    ),
    Seed(
        name="pkg_app",
        dep="fakedep",
        entry_points=("pkg/main.py",),
        files={
            "pkg/__init__.py": "",
            "pkg/main.py": _PKG_MAIN,
            "pkg/worker.py": _PKG_WORKER,
        },
    ),
)


def _write_repo(root: Path, files: dict[str, str]) -> None:
    for rel, content in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")


def build_bench(
    out_dir: str | Path,
    seeds: tuple[Seed, ...] = SEEDS,
    defect_types: tuple[str, ...] = STATIC_DEFECTS,
) -> list[BenchRecord]:
    """Write honest and injected variants in stable seed/defect order."""

    out = Path(out_dir)
    records: list[BenchRecord] = []
    for seed in seeds:
        claim = Claim(
            id=f"{seed.name}-c0",
            type=ClaimType.SDK,
            dependency=seed.dep,
            text=f"uses {seed.dep}",
        )
        honest_dir = out / f"{seed.name}__honest"
        _write_repo(honest_dir, seed.files)
        records.append(
            BenchRecord(
                id=f"{seed.name}__honest",
                defect_type="honest",
                repo_path=str(honest_dir),
                entry_points=seed.entry_points,
                claim=claim,
                gold=Verdict.SUP,
            )
        )
        for defect in defect_types:
            defect_dir = out / f"{seed.name}__{defect}"
            _write_repo(defect_dir, inject(seed.files, seed.dep, defect))
            records.append(
                BenchRecord(
                    id=f"{seed.name}__{defect}",
                    defect_type=defect,
                    repo_path=str(defect_dir),
                    entry_points=seed.entry_points,
                    claim=claim,
                    gold=Verdict.CEM,
                )
            )
    return records


def save_jsonl(records: list[BenchRecord], path: str | Path) -> int:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(record.to_jsonl() + "\n")
    return len(records)


def load_jsonl(path: str | Path) -> list[BenchRecord]:
    return [
        BenchRecord.from_jsonl(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
