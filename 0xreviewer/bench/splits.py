"""Deterministic split manifests for the real labeled benchmark."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from collections.abc import Iterable
from math import floor
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .real_labeled import RealLabeledRecord
from ..schema import Verdict

CanonicalSplit = Literal["train", "dev", "test"]

SPLIT_ORDER: tuple[CanonicalSplit, ...] = ("train", "dev", "test")
SPLIT_ALIASES: dict[str, CanonicalSplit] = {"mine": "train", "gate": "dev"}
DEFAULT_SPLIT_RATIOS: dict[CanonicalSplit, float] = {
    "train": 0.6,
    "dev": 0.2,
    "test": 0.2,
}


class SplitRecord(BaseModel):
    """One labeled claim assigned to a fixed experiment split."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    split: CanonicalSplit
    submission_id: str
    claim_id: str
    repo_url: str
    gold_verdict: Verdict
    source: str
    event: str
    award_status: str


class SplitManifest(BaseModel):
    """A reproducible train/dev/test split plus M5 aliases."""

    model_config = ConfigDict(extra="forbid")

    dataset_id: str = "real_186"
    seed: int = 0
    ratios: dict[CanonicalSplit, float] = Field(default_factory=lambda: dict(DEFAULT_SPLIT_RATIOS))
    aliases: dict[str, CanonicalSplit] = Field(default_factory=lambda: dict(SPLIT_ALIASES))
    records: tuple[SplitRecord, ...]

    @model_validator(mode="after")
    def _validate_records(self) -> SplitManifest:
        splits = {record.split for record in self.records}
        if not splits <= set(SPLIT_ORDER):
            raise ValueError(f"unknown split in manifest: {splits - set(SPLIT_ORDER)}")
        if any(split not in self.ratios for split in SPLIT_ORDER):
            raise ValueError("ratios must include train/dev/test")
        return self

    def canonical_split(self, name: str) -> CanonicalSplit:
        if name in SPLIT_ORDER:
            return name  # type: ignore[return-value]
        if name in self.aliases:
            return self.aliases[name]
        raise ValueError(
            f"unknown split {name!r}; expected train/dev/test or {sorted(self.aliases)}"
        )

    def records_for(self, name: str) -> tuple[SplitRecord, ...]:
        split = self.canonical_split(name)
        return tuple(record for record in self.records if record.split == split)


def build_split_manifest(
    records: Iterable[RealLabeledRecord],
    *,
    seed: int = 0,
    ratios: dict[CanonicalSplit, float] | None = None,
) -> SplitManifest:
    """Build a deterministic stratified manifest.

    Primary stratification is by verdict; source is included in the grouping so Devpost and
    ETHGlobal stay approximately balanced without adding a dependency such as scikit-learn.
    """
    selected_ratios = ratios or DEFAULT_SPLIT_RATIOS
    _validate_ratios(selected_ratios)
    grouped: dict[tuple[str, str], list[RealLabeledRecord]] = defaultdict(list)
    for record in records:
        grouped[(record.label.verdict.value, record.source)].append(record)

    split_records: list[SplitRecord] = []
    for group_key in sorted(grouped):
        ordered = sorted(
            grouped[group_key],
            key=lambda record: _stable_key(seed, group_key, record),
        )
        counts = _allocate_counts(len(ordered), selected_ratios)
        offset = 0
        for split in SPLIT_ORDER:
            next_offset = offset + counts[split]
            for record in ordered[offset:next_offset]:
                split_records.append(_split_record(record, split))
            offset = next_offset

    split_records.sort(key=lambda record: (record.split, record.submission_id, record.claim_id))
    return SplitManifest(seed=seed, ratios=dict(selected_ratios), records=tuple(split_records))


def split_manifest_hash(manifest: SplitManifest) -> str:
    """Stable short hash used in run manifests."""
    raw = manifest.model_dump_json().encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:12]


def _validate_ratios(ratios: dict[CanonicalSplit, float]) -> None:
    if set(ratios) != set(SPLIT_ORDER):
        raise ValueError("ratios must contain exactly train/dev/test")
    total = sum(ratios.values())
    if not 0.999 <= total <= 1.001:
        raise ValueError(f"split ratios must sum to 1.0, got {total}")
    if any(value < 0 for value in ratios.values()):
        raise ValueError("split ratios must be non-negative")


def _stable_key(seed: int, group_key: tuple[str, str], record: RealLabeledRecord) -> str:
    raw = f"{seed}:{group_key[0]}:{group_key[1]}:{record.id}:{record.claim.id}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _allocate_counts(
    n: int,
    ratios: dict[CanonicalSplit, float],
) -> dict[CanonicalSplit, int]:
    floors = {split: floor(n * ratios[split]) for split in SPLIT_ORDER}
    remaining = n - sum(floors.values())
    fractions = sorted(
        (
            (n * ratios[split] - floors[split], -SPLIT_ORDER.index(split), split)
            for split in SPLIT_ORDER
        ),
        reverse=True,
    )
    counts = dict(floors)
    for _, _, split in fractions[:remaining]:
        counts[split] += 1
    return counts


def _split_record(record: RealLabeledRecord, split: CanonicalSplit) -> SplitRecord:
    return SplitRecord(
        split=split,
        submission_id=record.id,
        claim_id=record.claim.id,
        repo_url=record.repo_url,
        gold_verdict=record.label.verdict,
        source=record.source,
        event=record.event,
        award_status=record.award_status,
    )
