"""Write a secret-free environment/accounting receipt for the sealed benchmark run."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from importlib import metadata
import platform
from pathlib import Path
import subprocess
import sys
from typing import Any

from benchmark.common import RUN_ID, canonical_sha256, read_json, sha256_file, write_json
from benchmark.run import DEEPSEEK_METHODS, METHODS


def audit(root: str | Path) -> dict[str, Any]:
    bench = Path(root).resolve()
    results = bench / "results" / RUN_ID
    seal_path = results / "prediction_seal.json"
    score_path = results / "scores" / "comparison.json"
    if not seal_path.is_file() or not score_path.is_file():
        raise ValueError("sealed predictions and score report are required before environment audit")

    method_receipts = {
        method: read_json(results / "receipts" / f"{method}.json") for method in METHODS
    }
    accounting = {
        method: {
            "requested_model": (
                "deterministic"
                if method not in DEEPSEEK_METHODS
                else "deepseek-chat"
            ),
            "provider_response_models": method_receipts[method].get(
                "provider_response_models", []
            ),
            "calls": method_receipts[method].get("provider_receipt_count", 0),
            "completed_calls": method_receipts[method].get("provider_completed_count", 0),
            "error_calls": method_receipts[method].get("provider_error_count", 0),
            "usage": method_receipts[method].get("usage"),
            "provider_reported_cost_usd": None,
            "cost_note": (
                "not applicable"
                if method not in DEEPSEEK_METHODS
                else "provider response did not include a monetary cost field"
            ),
        }
        for method in METHODS
    }
    total_usage = {
        key: sum(
            int((accounting[method].get("usage") or {}).get(key, 0))
            for method in DEEPSEEK_METHODS
        )
        for key in ("prompt_tokens", "completion_tokens", "total_tokens")
    }
    receipt = {
        "schema_version": "0xreviewer-external-environment-receipt-v1",
        "run_id": RUN_ID,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "repository": {
            "head": _git(bench.parent, "rev-parse", "HEAD"),
            "branch": _git(bench.parent, "branch", "--show-current"),
            "benchmark_worktree_state": "uncommitted_local_artifacts",
        },
        "environment": {
            "python": sys.version,
            "python_executable": sys.executable,
            "platform": platform.platform(),
            "packages": {
                name: _package_version(name)
                for name in ("appworld", "datasets", "openai", "pydantic", "scipy")
            },
        },
        "method_accounting": accounting,
        "deepseek_total_usage": total_usage,
        "prediction_seal_sha256": sha256_file(seal_path),
        "score_report_sha256": sha256_file(score_path),
        "protocol_sha256": sha256_file(bench / "protocol.json"),
        "upstream_manifest_sha256": sha256_file(bench / "upstream_manifest.json"),
        "secrets_retained": False,
        "provider_response_content_retained": False,
    }
    receipt["receipt_sha256"] = canonical_sha256(receipt)
    write_json(results / "environment_receipt.json", receipt)
    return receipt


def _package_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def _git(root: Path, *args: str) -> str | None:
    completed = subprocess.run(
        ("git", "-c", f"safe.directory={root.as_posix()}", *args),
        cwd=root,
        text=True,
        encoding="utf-8",
        capture_output=True,
        check=False,
    )
    value = completed.stdout.strip()
    return value if completed.returncode == 0 and value else None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="benchmark")
    args = parser.parse_args(argv)
    receipt = audit(args.root)
    print(
        {
            "status": "audited",
            "total_tokens": receipt["deepseek_total_usage"]["total_tokens"],
            "receipt_sha256": receipt["receipt_sha256"],
        }
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
