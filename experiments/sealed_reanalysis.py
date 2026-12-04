"""Re-analysis of already sealed predictions (camera-ready Table S13 and Section S8 counts).

Nothing is rerun and no model is called; every number is read off released predictions.

R2   the evidence level behind every controlled-suite SUP verdict
R2b  Final-151 SUP verdicts that rely on the l=2 weight, with a strict-l=3 sensitivity
R3   the rule behind every Final-151 CEM verdict, joined with the adjudicated labels
R4   per-claim wall-clock time recorded in the sealed controlled-suite predictions (Table S13)

    python -m experiments.sealed_reanalysis [--out FILE]

The result is compared with results/camera-ready/sealed-reanalysis.json.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
CONTROLLED = ROOT / "benchmark" / "results"
FINAL = ROOT / "results" / "final-151-horizontal-comparison-20260723-v1" / "predictions"
ADJUDICATED = (
    ROOT / "data" / "frozen" / "final-eval-v2" / "third-human-adjudicated-cutoff-corrected"
    / "FINAL_151_HUMAN_ADJUDICATED.cutoff-corrected.md"
)
SEALED = ROOT / "results" / "camera-ready" / "sealed-reanalysis.json"
HUMAN = {"是": "cem", "否": "sup", "部分": "part", "不确定": "inc"}
RUNTIME_METHODS = (
    ("external-cem-3bench-v4-completeness-gate-posthoc", "0xreviewer_atomic"),
    ("external-cem-3bench-v5-cmu-paper-reviewer-adapter", "cmu_paper_reviewer_cem_adapter"),
    ("external-cem-3bench-v2-six-methods", "agent_as_a_judge_full_repository"),
    ("external-cem-3bench-v2-six-methods", "codevisionary_full_repository"),
)


def jsonl(path: Path) -> list[dict[str, Any]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def adjudicated() -> dict[str, str]:
    """Adjudicated verdict per Final-151 claim, read from the released label form."""
    gold = {}
    for line in ADJUDICATED.read_text(encoding="utf-8").splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if line.startswith("| ") and cells[0].isdigit():
            gold[f"real-labeled-{int(cells[0]):03d}-c0"] = HUMAN[cells[10]]
    return gold


def survey(row: dict[str, Any]) -> dict[str, Any] | None:
    detail = next(
        (item["detail"] for item in row["evidence"] if item["pointer"] == "evidence_query_receipt"),
        "",
    )
    start = detail.find('{"atoms"')
    return json.JSONDecoder().raw_decode(detail[start:])[0] if start >= 0 else None


def strict_verdict(levels: list[str]) -> str:
    """Frozen dev-35 policy with l=2 demoted to literal presence (sensitivity only)."""
    strict = ["present" if level == "repo_invoked" else level for level in levels]
    invoked, present, missing = (strict.count(k) for k in ("path_invoked", "present", "missing"))
    n = invoked + present + missing
    if invoked and missing:
        return "part"
    if n and (2 * invoked + present) * 3 >= 2 * 2 * n:
        return "sup"
    return "part" if invoked or present else "inc"


def runtime(path: Path) -> dict[str, Any] | None:
    ms = sorted(
        row["runtime_ms"] for row in jsonl(path) if isinstance(row.get("runtime_ms"), (int, float))
    )
    if not ms:
        return None
    return {
        "n": len(ms),
        "p50_s": round(ms[len(ms) // 2] / 1000, 3),
        "p95_s": round(ms[int(0.95 * (len(ms) - 1))] / 1000, 3),
        "total_s": round(sum(ms) / 1000, 1),
    }


def analyse() -> dict[str, Any]:
    out: dict[str, Any] = {
        "model_calls": 0,
        "scope": "post-hoc re-analysis of sealed predictions; reported numbers unchanged",
    }
    controlled = jsonl(
        CONTROLLED / "external-cem-3bench-v4-completeness-gate-posthoc" / "predictions"
        / "0xreviewer_atomic.jsonl"
    )
    sups = [row for row in controlled if row["verdict"] == "sup"]
    out["R2_controlled_sup"] = {
        "sup_predictions": len(sups),
        "by_level": dict(Counter(row["evidence_level"] for row in sups)),
        "by_pointer_file": dict(Counter(row["evidence_pointer"].split(":")[0] for row in sups)),
        "note": "RepoExec/DevEval main.py holds only the extracted anchor callable "
        "(benchmark/common.py); AppWorld uses declared module scope",
    }

    gold = adjudicated()
    out["R2b_final151_sup_l2_exposure"] = {}
    out["R3_final151_cem_provenance"] = {}
    for cohort in ("accuracy", "prevalence"):
        rows = jsonl(FINAL / f"0xreviewer_evidence_survey__{cohort}.jsonl")
        exposure: Counter[str] = Counter()
        flips, cems = [], []
        for row in rows:
            facts = survey(row)
            levels = [atom["level"] for atom in facts["atoms"]] if facts else []
            if row["verdict"] == "sup":
                exposure["sup"] += 1
                exposure["has_l2_atom"] += "repo_invoked" in levels
                if strict_verdict(levels) != "sup":
                    flips.append({
                        "claim_id": row["claim_id"],
                        "adjudicated": gold[row["claim_id"]],
                        "levels": levels,
                    })
            if row["verdict"] == "cem":
                kinds = sorted({d["kind"] for d in (facts or {}).get("contribution_defects", [])})
                cems.append({
                    "claim_id": row["claim_id"],
                    "adjudicated": gold[row["claim_id"]],
                    "contribution_defect_kinds": kinds,
                    "any_atom_invoked": any(
                        level in ("repo_invoked", "path_invoked") for level in levels
                    ),
                })
        out["R2b_final151_sup_l2_exposure"][cohort] = {
            **exposure,
            "strict_l3_sup_to_part": len(flips),
            "strict_flips_by_adjudicated": dict(Counter(flip["adjudicated"] for flip in flips)),
            "flips": flips,
        }
        out["R3_final151_cem_provenance"][cohort] = {
            "cem_predictions": len(cems),
            "by_adjudicated": dict(Counter(cem["adjudicated"] for cem in cems)),
            "from_contribution_probe": sum(bool(cem["contribution_defect_kinds"]) for cem in cems),
            "rows": cems,
        }

    out["R4_runtime_from_sealed_predictions"] = {
        name: runtime(CONTROLLED / run / "predictions" / f"{name}.jsonl")
        for run, name in RUNTIME_METHODS
    }
    return out


def run(out: Path | None = None) -> dict[str, Any]:
    out = (out or ROOT / "runs" / "sealed-reanalysis.json").resolve()
    result = analyse()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )
    sealed = json.loads(SEALED.read_text(encoding="utf-8"))
    return {
        **result,
        "matches_sealed": result == sealed,
        "differing_sections": sorted(key for key in sealed if result.get(key) != sealed[key]),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", type=Path, help="default: runs/sealed-reanalysis.json")
    args = parser.parse_args(argv)
    result = run(args.out)
    brief = {
        "R2_controlled_sup": result["R2_controlled_sup"],
        "R3_cem_by_adjudicated": {
            cohort: value["by_adjudicated"]
            for cohort, value in result["R3_final151_cem_provenance"].items()
        },
        "R4_runtime_from_sealed_predictions": result["R4_runtime_from_sealed_predictions"],
        "matches_sealed": result["matches_sealed"],
        "differing_sections": result["differing_sections"],
    }
    print(json.dumps(brief, indent=2, ensure_ascii=False))
    return 0 if result["matches_sealed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
