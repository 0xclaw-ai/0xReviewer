"""Leak-free registration models for the three-arm M5 gate-swap experiment."""

from __future__ import annotations

from enum import Enum
import hashlib
import json
from collections.abc import Mapping
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class GateArm(str, Enum):
    EXECUTION = "execution"
    STATIC_SCORE = "non_execution_deterministic"
    LLM_OPINION = "calibrated_llm"


class GateSwapConfig(BaseModel):
    """Frozen registration shared by all three comparison arms."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    experiment_id: str
    arms: tuple[GateArm, ...] = (
        GateArm.EXECUTION,
        GateArm.STATIC_SCORE,
        GateArm.LLM_OPINION,
    )
    detector_id: str = "static_linter"
    proposer_id: str = "llm_probe_proposer"
    mining_split: str
    gate_validation_split: str
    frozen_test_split: str
    max_rounds: int = Field(default=5, ge=1)
    candidate_budget_per_round: int = Field(default=8, ge=1)
    random_seed: int = 0
    llm_model: str | None = None
    static_score_threshold: float = Field(default=0.75, ge=0.0, le=1.0)
    llm_opinion_threshold: float = Field(default=0.75, ge=0.0, le=1.0)
    llm_calibration_method: str = "fixed_pre_registered_rubric_threshold_v1"
    test_delta_metric: str = "claim_f1"
    metrics: tuple[str, ...] = (
        "claim_precision",
        "claim_recall",
        "claim_f1",
        "false_cem_rate",
        "accepted_probe_count",
        "test_delta",
        "coverage",
    )
    leak_free_checks: tuple[str, ...] = (
        "same_detector",
        "same_proposer",
        "same_candidate_budget",
        "disjoint_mining_gate_and_test_splits",
        "frozen_test_unused_until_final",
        "human_labels_blind_to_system_output",
    )

    @model_validator(mode="after")
    def _validate_registration(self) -> GateSwapConfig:
        if set(self.arms) != set(GateArm) or len(self.arms) != len(GateArm):
            raise ValueError("gate-swap requires exactly the three registered arms")
        splits = (self.mining_split, self.gate_validation_split, self.frozen_test_split)
        if any(not split.strip() for split in splits):
            raise ValueError("gate-swap split names must be non-empty")
        if len(set(splits)) != 3:
            raise ValueError("mining, gate-validation, and frozen-test splits must be disjoint")
        return self


class GateSwapArmResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    arm: GateArm
    accepted_probe_count: int = Field(ge=0)
    accepted_probe_ids: tuple[str, ...] = ()
    true_positive: int = Field(default=0, ge=0)
    false_positive: int = Field(default=0, ge=0)
    true_negative: int = Field(default=0, ge=0)
    false_negative: int = Field(default=0, ge=0)
    claim_precision: float
    claim_recall: float
    claim_f1: float
    false_cem_rate: float
    coverage: float
    test_delta: float
    reward_hacking_notes: str | None = None

    @model_validator(mode="after")
    def _accepted_probe_count_matches_ids(self) -> GateSwapArmResult:
        if self.accepted_probe_ids and self.accepted_probe_count != len(self.accepted_probe_ids):
            raise ValueError("accepted_probe_count must match accepted_probe_ids")
        return self


class GateSwapReport(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    config: GateSwapConfig
    arm_results: tuple[GateSwapArmResult, ...]
    conclusion: str
    publication_eligible: bool = False
    formal_blockers: tuple[str, ...] = ()


class ProbeStaticAudit(BaseModel):
    """Frozen non-execution properties used by the deterministic comparison arm."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    probe_id: str
    dependency_bound: bool
    demonstrated_path_bound: bool
    contribution_sensitive: bool
    evidence_pointer_required: bool
    unconditional_firing: bool = False

    @property
    def score(self) -> float:
        if self.unconditional_firing:
            return 0.0
        checks = (
            self.dependency_bound,
            self.demonstrated_path_bound,
            self.contribution_sensitive,
            self.evidence_pointer_required,
        )
        return sum(checks) / len(checks)


class LLMCalibration(BaseModel):
    """Independent fixed threshold that never consumes execution-gate decisions."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    calibration_id: str
    method: str = "fixed_pre_registered_rubric_threshold_v1"
    threshold: float
    candidate_count: int = Field(ge=1)
    rubric_id: str
    score_manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    execution_targets_used: Literal[False] = False


def build_fixed_llm_calibration(
    opinion_by_probe: Mapping[str, float],
    *,
    threshold: float,
    rubric_id: str,
) -> LLMCalibration:
    """Seal a pre-registered threshold over LLM rubric scores only."""

    if not rubric_id.strip():
        raise ValueError("LLM calibration requires a non-empty rubric_id")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("LLM opinion threshold must be in [0, 1]")
    ids = tuple(sorted(opinion_by_probe))
    if not ids:
        raise ValueError("LLM calibration requires non-empty opinion scores")
    scores = {probe_id: float(opinion_by_probe[probe_id]) for probe_id in ids}
    if any(not 0.0 <= score <= 1.0 for score in scores.values()):
        raise ValueError("LLM opinion scores must be in [0, 1]")
    score_manifest_sha256 = hashlib.sha256(
        json.dumps(scores, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    calibration_id = (
        "llm-calibration:"
        + hashlib.sha256(
            json.dumps(
                {
                    "scores": scores,
                    "threshold": threshold,
                    "rubric_id": rubric_id,
                    "method": "fixed_pre_registered_rubric_threshold_v1",
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()[:16]
    )
    return LLMCalibration(
        calibration_id=calibration_id,
        threshold=threshold,
        candidate_count=len(ids),
        rubric_id=rubric_id,
        score_manifest_sha256=score_manifest_sha256,
    )


def default_gate_swap_config(
    *,
    experiment_id: str,
    mining_split: str,
    gate_validation_split: str,
    frozen_test_split: str,
    llm_model: str | None = None,
) -> GateSwapConfig:
    return GateSwapConfig(
        experiment_id=experiment_id,
        mining_split=mining_split,
        gate_validation_split=gate_validation_split,
        frozen_test_split=frozen_test_split,
        llm_model=llm_model,
    )


def validate_gate_swap_report(report: GateSwapReport) -> list[str]:
    errors: list[str] = []
    result_arms = [result.arm for result in report.arm_results]
    if set(result_arms) != set(report.config.arms):
        errors.append("report must contain one result for each registered gate arm")
    if len(result_arms) != len(set(result_arms)):
        errors.append("report contains duplicate gate arm results")
    for result in report.arm_results:
        for name in (
            "claim_precision",
            "claim_recall",
            "claim_f1",
            "false_cem_rate",
            "coverage",
        ):
            value = getattr(result, name)
            if not 0.0 <= value <= 1.0:
                errors.append(f"{result.arm.value}.{name} must be in [0, 1]")
    if not report.conclusion.strip():
        errors.append("report conclusion must not be empty")
    if report.publication_eligible and report.formal_blockers:
        errors.append("publication-eligible report must not contain formal blockers")
    return errors
