"""Probe selection over disjoint mining and validation records.

This module does not train model parameters.  A proposer may suggest probes, but the production
loop admits them only through :class:`ExecutionGate`.  The non-execution and LLM-opinion gates
are implemented comparison arms for the pre-registered M5 isolation; ``evolve_once`` rejects
them so an experimental counterfactual cannot silently become the production acceptance gate.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Mapping, Sequence
import math

from ..bench.dataset import BenchRecord, to_submission
from .probe import Probe
from ..schema import Claim, Submission, Verdict

Detector = Callable[[Submission, Claim], Verdict]


def mine(detector: Detector, records: Iterable[BenchRecord]) -> list[BenchRecord]:
    """Return detector misses without changing their construction-known gold."""

    misses: list[BenchRecord] = []
    for record in records:
        submission = to_submission(record)
        if detector(submission, record.claim) is not record.gold:
            misses.append(record)
    return misses


class Gate(ABC):
    production_eligible: bool = True

    @abstractmethod
    def accept(
        self,
        detector: Detector,
        probe: Probe,
        records: Sequence[BenchRecord],
    ) -> bool: ...


class ExecutionGate(Gate):
    """Accept only a strict accuracy improvement with no newly introduced false CEM."""

    def accept(
        self,
        detector: Detector,
        probe: Probe,
        records: Sequence[BenchRecord],
    ) -> bool:
        base_correct = 0
        combined_correct = 0
        new_false_cem = 0
        for record in records:
            submission = to_submission(record)
            base = detector(submission, record.claim)
            fired = probe.check(submission, record.claim)
            combined = fired.verdict if fired is not None else base
            base_correct += base is record.gold
            combined_correct += combined is record.gold
            if record.gold is Verdict.SUP and combined is Verdict.CEM and base is not Verdict.CEM:
                new_false_cem += 1
        return combined_correct > base_correct and new_false_cem == 0


class StaticScoreGate(Gate):
    """Comparison-only gate over a frozen deterministic probe-audit score manifest."""

    production_eligible = False

    def __init__(self, score_by_probe: Mapping[str, float], *, threshold: float) -> None:
        self._scores = _validated_scores(score_by_probe)
        self.threshold = _finite_threshold(threshold)

    def accept(
        self,
        detector: Detector,
        probe: Probe,
        records: Sequence[BenchRecord],
    ) -> bool:
        del detector, records
        if probe.id not in self._scores:
            raise ValueError(f"static score manifest has no entry for probe {probe.id!r}")
        return self._scores[probe.id] >= self.threshold


class LLMOpinionGate(Gate):
    """Comparison-only gate over frozen, calibration-split LLM opinion scores.

    The class never calls a provider.  The M5 harness freezes the proposer/opinion artifact,
    calibrates its threshold without test access, and passes the resulting score map here.  It is
    deliberately ineligible for ``evolve_once`` and therefore cannot accept a production probe.
    """

    production_eligible = False

    def __init__(
        self,
        opinion_by_probe: Mapping[str, float],
        *,
        threshold: float,
        calibration_id: str,
    ) -> None:
        if not calibration_id.strip():
            raise ValueError("LLMOpinionGate requires a non-empty calibration_id")
        self._opinions = _validated_scores(opinion_by_probe)
        self.threshold = _finite_threshold(threshold)
        self.calibration_id = calibration_id

    def accept(
        self,
        detector: Detector,
        probe: Probe,
        records: Sequence[BenchRecord],
    ) -> bool:
        del detector, records
        if probe.id not in self._opinions:
            raise ValueError(f"LLM opinion artifact has no entry for probe {probe.id!r}")
        return self._opinions[probe.id] >= self.threshold


def _validated_scores(values: Mapping[str, float]) -> dict[str, float]:
    if not values:
        raise ValueError("gate score manifest must not be empty")
    scores: dict[str, float] = {}
    for probe_id, raw in values.items():
        if not probe_id.strip():
            raise ValueError("gate score manifest contains an empty probe id")
        score = float(raw)
        if not math.isfinite(score) or not 0.0 <= score <= 1.0:
            raise ValueError(f"gate score for {probe_id!r} must be finite and in [0, 1]")
        scores[probe_id] = score
    return scores


def _finite_threshold(value: float) -> float:
    threshold = float(value)
    if not math.isfinite(threshold):
        raise ValueError("gate threshold must be finite")
    return threshold


def evolve_once(
    detector: Detector,
    mining_records: Sequence[BenchRecord],
    gate_validation_records: Sequence[BenchRecord],
    *,
    propose: Callable[[list[BenchRecord]], Iterable[Probe]],
    gate: Gate,
) -> list[Probe]:
    """Mine on one split and admit candidates on a disjoint validation split."""

    if not getattr(gate, "production_eligible", True):
        raise ValueError(
            f"{type(gate).__name__} is comparison-only and cannot accept production probes"
        )

    mining_ids = {record.id for record in mining_records}
    validation_ids = {record.id for record in gate_validation_records}
    overlap = mining_ids & validation_ids
    if overlap:
        raise ValueError(f"mining and gate-validation records overlap: {sorted(overlap)}")
    misses = mine(detector, mining_records)
    candidates = tuple(propose(misses))
    return [probe for probe in candidates if gate.accept(detector, probe, gate_validation_records)]
