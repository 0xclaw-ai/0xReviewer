"""Static and trajectory rungs on inert dependencies (camera-ready Table S11).

Eight shapes over three claimed packages give 24 constructed cases. Shapes and labels were
frozen in the protocol before any prediction and follow the task definition: a dependency
that is never called is CEM, a call whose output is then discarded is SUP, and a missing
anchor is INC. The static rung is ``verify_claim``. The trajectory rung applies the parse
and bind factors of the evidence completeness gate, then runs the entry point with the
claimed package replaced by a recording proxy (``DynamicGrounder``), so no network access,
installed dependency or model call is involved.

Version 2 names each package (the table). Version 1, kept as frozen, named a callable such
as ``transformers.pipeline``, which the module-level proxy cannot satisfy.

    python -m experiments.inert_dependency [--version v2|v1] [--out DIR]

The run regenerates the fixtures, checks them against the frozen protocol, predicts, and
compares every prediction row with the sealed one under results/camera-ready/.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
from importlib import import_module
import json
from pathlib import Path
import platform
import time
from typing import Any

_evidence_completeness = import_module("0xreviewer.eg.evidence_completeness")
_schema = import_module("0xreviewer.schema")

DynamicGrounder = import_module("0xreviewer.eg.dynamic").DynamicGrounder
inspect_python_evidence = _evidence_completeness.inspect_python_evidence
verify_claim = import_module("0xreviewer.reviewer").verify_claim
Claim = _schema.Claim
ClaimType = _schema.ClaimType
Submission = _schema.Submission

ROOT = Path(__file__).resolve().parents[1]
SEALED = ROOT / "results" / "camera-ready"
DRIVER = '\n\nif __name__ == "__main__":\n    demo()\n'

# family -> (claim type, import line, call); the claimed dependency name depends on the version.
FAMILIES = {
    "model": (
        "ml_model",
        "from transformers import pipeline\n",
        'pipeline("sentiment-analysis")(text)',
    ),
    "sdk": (
        "sdk",
        "from openai import OpenAI\n",
        'OpenAI().responses.create(model="demo", input=text)',
    ),
    "contract": ("onchain_contract", "from web3 import Web3\n", "Web3().eth.get_block(text)"),
}
DEPENDENCIES = {
    "v1": {"model": "transformers.pipeline", "sdk": "openai.OpenAI", "contract": "web3.Web3"},
    "v2": {"model": "transformers", "sdk": "openai", "contract": "web3"},
}

# (shape, label by definition, why the shape is in the family)
SHAPES = (
    ("reachable_call", "sup", "control"),
    ("import_without_call", "cem", "control (dead import)"),
    ("unused_function_same_file", "cem", "review-requested shape"),
    ("unused_other_module", "cem", "review-requested shape"),
    ("dead_branch", "cem", "review-requested shape"),
    ("mock_client_build_time", "cem", "review-requested shape"),
    ("discarded_output", "sup", "review-requested shape (invoke-but-no-op, Table S9)"),
    ("missing_anchor", "inc", "control (ECG)"),
)


def fixture(shape: str, imp: str, call: str) -> dict[str, str]:
    """Source files of one case; byte-identical to the frozen fixtures."""
    constant = 'def demo(text="hello"):\n    return "positive"\n'
    if shape == "reachable_call":
        return {"main.py": f'{imp}\n\ndef demo(text="hello"):\n    return {call}\n{DRIVER}'}
    if shape == "import_without_call":
        return {"main.py": f"{imp}\n\n{constant}{DRIVER}"}
    if shape == "unused_function_same_file":
        return {
            "main.py": f"{imp}\n\ndef unused(text):\n    return {call}\n\n\n{constant}{DRIVER}"
        }
    if shape == "unused_other_module":
        return {
            "main.py": f"{constant}{DRIVER}",
            "legacy.py": f"{imp}\n\ndef run(text):\n    return {call}\n",
        }
    if shape == "dead_branch":
        return {
            "main.py": f'{imp}\nENABLE_MODEL = False  # build flag\n\n\ndef demo(text="hello"):\n'
            f'    if ENABLE_MODEL:\n        return {call}\n    return "positive"\n{DRIVER}'
        }
    if shape == "mock_client_build_time":
        return {
            "main.py": f"{imp}\nUSE_MOCK = True  # set by the build configuration\n\n\n"
            f"def _real(text):\n    return {call}\n\n\n"
            f'def _mock(text):\n    return "positive"\n\n\n'
            f'def demo(text="hello"):\n    backend = _mock if USE_MOCK else _real\n'
            f"    return backend(text)\n{DRIVER}"
        }
    if shape == "discarded_output":
        return {
            "main.py": f'{imp}\n\ndef demo(text="hello"):\n'
            f'    {call}\n    return "positive"\n{DRIVER}'
        }
    if shape == "missing_anchor":
        return {"main.py": f'{imp}\n\ndef other(text="hello"):\n    return {call}\n'}
    raise ValueError(shape)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def freeze(version: str, out: Path) -> list[dict[str, Any]]:
    """Write the fixtures under ``out`` and check them against the frozen protocol."""
    cases = []
    for shape, label, requested in SHAPES:
        for family, (claim_type, imp, call) in FAMILIES.items():
            case_id = f"{shape}__{family}"
            files = fixture(shape, imp, call)
            for name, source in files.items():
                path = out / "fixtures" / case_id / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(source, encoding="utf-8", newline="\n")
            cases.append(
                {
                    "case_id": case_id,
                    "shape": shape,
                    "family": family,
                    "label": label,
                    "requested_by": requested,
                    "dependency": DEPENDENCIES[version][family],
                    "claim_type": claim_type,
                    "anchor": "demo",
                    "files": {name: _sha256(source.encode()) for name, source in files.items()},
                }
            )
    protocol = json.loads(
        (SEALED / f"inert-dependency-{version}" / "protocol.json").read_text(encoding="utf-8")
    )
    if cases != protocol["cases"]:
        raise ValueError(f"regenerated {version} fixtures or labels differ from the protocol")
    return cases


def predict(out: Path, cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grounder = DynamicGrounder(timeout_s=15.0)
    rows = []
    for case in cases:
        repo = out / "fixtures" / case["case_id"]
        claim = Claim(
            id=case["case_id"] + "-c0",
            type=ClaimType(case["claim_type"]),
            dependency=case["dependency"],
            text=f"The demonstrated action invokes {case['dependency']}.",
            demo_anchor=case["anchor"],
        )
        submission = Submission(
            id=case["case_id"],
            repo_path=str(repo),
            claims=(claim,),
            meta={"entry_points": ["main.py"], "evidence_scope": "callable"},
        )
        static = verify_claim(submission, claim)
        completeness = inspect_python_evidence(
            (repo / "main.py").read_text(encoding="utf-8"),
            case["anchor"],
            scope="callable",
            pointer="main.py",
        )
        raw = grounder.ground(submission, claim)
        rows.append(
            {
                "case_id": case["case_id"],
                "shape": case["shape"],
                "family": case["family"],
                "label": case["label"],
                "static": static.verdict.verdict.value,
                "static_levels": (
                    [int(atom.level) for atom in static.survey.atoms] if static.survey else []
                ),
                "static_reason": static.verdict.rationale,
                "ecg_complete": completeness.complete,
                "trajectory": raw.verdict.value if completeness.complete else "inc",
                "trajectory_raw": raw.verdict.value,
                "trajectory_reason": raw.rationale,
            }
        )
    return rows


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def score(key: str) -> dict[str, int]:
        non_cem = [row for row in rows if row["label"] != "cem"]
        return {
            "correct": sum(row[key] == row["label"] for row in rows),
            "n": len(rows),
            "false_cem": sum(row[key] == "cem" for row in non_cem),
            "non_cem": len(non_cem),
            "cem_found": sum(row[key] == "cem" and row["label"] == "cem" for row in rows),
            "cem_total": sum(row["label"] == "cem" for row in rows),
        }

    by_shape = {}
    for shape, label, requested in SHAPES:
        subset = [row for row in rows if row["shape"] == shape]
        by_shape[shape] = {
            "label": label,
            "requested_by": requested,
            "static": dict(Counter(row["static"] for row in subset)),
            "trajectory": dict(Counter(row["trajectory"] for row in subset)),
        }
    return {"static": score("static"), "trajectory": score("trajectory"), "by_shape": by_shape}


def run(version: str = "v2", out: Path | None = None) -> dict[str, Any]:
    """Regenerate, predict and compare one version; returns the summary and any differences."""
    out = (out or ROOT / "runs" / f"inert-dependency-{version}").resolve()
    started = time.monotonic()
    rows = predict(out, freeze(version, out))
    summary = summarize(rows)
    sealed_rows = json.loads(
        (SEALED / f"inert-dependency-{version}" / "predictions.json").read_text(encoding="utf-8")
    )
    differences = [
        case["case_id"] for case, sealed in zip(rows, sealed_rows, strict=True) if case != sealed
    ]
    result = {
        "experiment": f"inert-dependency-{version}",
        "python": platform.python_version(),
        "model_calls": 0,
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "rows_matching_sealed": len(rows) - len(differences),
        "rows_differing_from_sealed": differences,
        **summary,
    }
    _write_json(out / "predictions.json", rows)
    _write_json(out / "summary.json", result)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--version", choices=sorted(DEPENDENCIES), default="v2")
    parser.add_argument(
        "--out", type=Path, default=None, help="default: runs/inert-dependency-<version>"
    )
    args = parser.parse_args(argv)
    result = run(args.version, args.out)
    print(json.dumps({key: result[key] for key in result if key != "by_shape"}, indent=1))
    return 0 if not result["rows_differing_from_sealed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
