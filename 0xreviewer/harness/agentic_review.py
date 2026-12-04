"""CLI for one autonomous E2B dynamic review."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import signal
import sys

from ..agentic.dynamic_agent import E2BSandboxAgentExplorer
from ..agentic.dynamic_reviewer import AutonomousDynamicVerifier, write_autonomous_review
from ..agentic.report import EventLog
from ..bench.real_labeled import load_real_labeled_markdown
from ..bench.repos import materialize_repos_for_records
from .backends import resolve_openai_compatible_endpoint
from .env import load_dotenv


_DEFAULT_BUDGET_SECONDS = 600
_DEFAULT_AGENT_MODEL = "gpt-5.4-mini"


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--submission-id", required=True)
    parser.add_argument("--repo-cache-dir", default=".cache/repos")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--agent-model", default=_DEFAULT_AGENT_MODEL)
    parser.add_argument("--budget-seconds", type=int, default=_DEFAULT_BUDGET_SECONDS)
    parser.add_argument("--repo-pins", default="dataset/repo_pins_v1.jsonl")
    parser.add_argument(
        "--base-url",
        default=None,
        help="OpenAI-compatible Chat Completions endpoint",
    )
    args = parser.parse_args(argv)

    _preflight_environment(parser)
    if args.budget_seconds < 300:
        parser.error("autonomous dynamic review requires --budget-seconds >= 300")
    records = load_real_labeled_markdown(args.dataset)
    selected = [item for item in records if item.id == args.submission_id]
    if len(selected) != 1:
        parser.error(f"submission ID {args.submission_id!r} was not found exactly once")
    materialized = materialize_repos_for_records(
        selected,
        args.repo_cache_dir,
        clone=False,
    )
    if not any(item.status == "available" for item in materialized):
        parser.error(
            "local repo cache is unavailable; autonomous mode never clones on the host. "
            f"Expected cached repos under {Path(args.repo_cache_dir) / args.submission_id}"
        )

    record = selected[0]
    out = Path(args.out_dir)
    previous_handler = signal.getsignal(signal.SIGALRM)

    def autonomous_timeout(_signum: int, _frame: object) -> None:
        raise TimeoutError(f"hard project budget exhausted after {args.budget_seconds}s")

    signal.signal(signal.SIGALRM, autonomous_timeout)
    signal.setitimer(signal.ITIMER_REAL, args.budget_seconds)
    agent_base_url, agent_api_key = resolve_openai_compatible_endpoint(
        model=args.agent_model,
        base_url=args.base_url,
    )
    try:
        with EventLog(out / "events.jsonl") as events:
            review = AutonomousDynamicVerifier(
                explorer=E2BSandboxAgentExplorer(
                    base_url=agent_base_url,
                    api_key=agent_api_key,
                ),
                budget_s=args.budget_seconds,
            ).review(
                record,
                materialized,
                repo_pins_path=args.repo_pins,
                model_id=args.agent_model,
                model_base_url=agent_base_url,
                on_event=events.emit,
            )
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)
    write_autonomous_review(review, out)
    print(
        json.dumps(
            {
                "duration_s": round(review.duration_s, 3),
                "out_dir": str(out),
                "replays": len(review.replays),
                "status": review.status,
                "verdicts": [item.verdict.value for item in review.replays],
            },
            sort_keys=True,
        )
    )
    return 0 if review.status in {"complete", "partial"} else 2


def _preflight_environment(parser: argparse.ArgumentParser) -> None:
    if sys.version_info < (3, 13):
        parser.error(
            f"Python 3.13+ is required; current interpreter is {sys.version.split()[0]}"
        )


if __name__ == "__main__":
    raise SystemExit(main())
