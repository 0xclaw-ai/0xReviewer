from __future__ import annotations

from pathlib import Path
import re

import pytest

from experiments.catalog import CATALOG
from experiments.run import build_command, main, validate_catalog


REPO = Path(__file__).resolve().parents[1]


def test_catalog_is_complete_and_resolvable() -> None:
    assert not validate_catalog(REPO)
    assert len(CATALOG) == 32
    assert {spec.group for spec in CATALOG} == {
        "camera_ready",
        "controlled_external",
        "efficiency",
        "final151",
        "native_metrics",
        "packaged_checkers",
        "reproduction",
        "reviewer_baseline",
        "statistics_and_ablation",
    }


def test_dispatcher_dry_run_has_no_shell_interpolation(capsys) -> None:
    assert main(["run", "external.predict.0xreviewer", "--dry-run"]) == 0
    output = capsys.readouterr().out
    assert "benchmark.run" in output
    assert "0xreviewer_atomic" in output


def test_diagnostic_experiment_requires_explicit_opt_in() -> None:
    pilot = next(spec for spec in CATALOG if spec.id == "gate.mechanism_pilot")
    with pytest.raises(PermissionError, match="diagnostic-only"):
        build_command(pilot)
    assert "0xreviewer.harness.gate_swap_experiment" in build_command(
        pilot, allow_diagnostic=True
    )


def test_experiment_code_contains_no_host_specific_defaults() -> None:
    path_pattern = re.compile(
        r"[A-Za-z]:\\(?:Users|conda_envs|0xReviewer|AI)\\",
        flags=re.IGNORECASE,
    )
    offenders: list[str] = []
    for root in (REPO / "benchmark", REPO / "experiments"):
        for path in root.glob("*.py"):
            if path_pattern.search(path.read_text(encoding="utf-8")):
                offenders.append(path.relative_to(REPO).as_posix())
    assert not offenders
