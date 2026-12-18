"""The 0xreviewer command.

    0xreviewer review TARGET --dep NAME [--dep NAME ...] --entry FILE [--anchor NAME] [--json]
    0xreviewer demo                                       offline mechanism demonstration
    0xreviewer reproduce [--quick] [--only SECTION ...]   recompute every number in the paper
    0xreviewer list | check | run EXPERIMENT [-- ARGS]    the registered experiment catalog

`review` decides, for each claimed dependency, whether the declared entry file invokes it. It
reads source code only: nothing in TARGET is executed and no model is called. A URL TARGET is
cloned with git first. `reproduce`, `list`, `check` and `run` need the data and scripts of a
clone of the repository.

Python cannot spell `import 0xreviewer` because `0x` starts a hexadecimal literal, so this
package has an importable name and loads 0xreviewer with importlib.
"""

from __future__ import annotations

import argparse
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
from importlib.util import find_spec
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import tempfile
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = "https://github.com/0xclaw-ai/0xReviewer"
CHECKOUT = (ROOT / "pyproject.toml").is_file() and (ROOT / "experiments" / "reproduce.py").is_file()
CHECKOUT_COMMANDS = {
    "reproduce": "recompute every number printed in the paper",
    "list": "list the registered experiments",
    "check": "validate the experiment catalog",
    "run": "run one registered experiment",
}
URL_PREFIXES = ("https://", "http://", "ssh://", "git@", "file://")
CLAIM_TYPES = ("sdk", "ml_model", "onchain_contract", "capability", "deployment")
LEGEND = (
    "SUP invoked | CEM named but not invoked | PART partial or non-production use | "
    "INC evidence incomplete, no decision"
)


class ReviewError(Exception):
    """A review target that cannot be read."""


def package_version() -> str:
    try:
        return version("0xreviewer")
    except PackageNotFoundError:
        return "unknown (not installed)"


def review_repository(
    repo: Path,
    dependencies: list[str],
    *,
    entry: str,
    anchor: str | None = None,
    claim_type: str = "sdk",
) -> list[dict[str, str]]:
    """Verify one claim per dependency against the entry file of a local repository."""
    schema = import_module("0xreviewer.schema")
    verify_claim = import_module("0xreviewer.reviewer").verify_claim
    rows = []
    for index, dependency in enumerate(dependencies, start=1):
        submission = schema.Submission(
            id=repo.name or "submission",
            repo_path=str(repo),
            meta={
                "entry_points": [_relative_entry(repo, entry)],
                "evidence_scope": "callable" if anchor else "module",
            },
        )
        claim = schema.Claim(
            id=f"claim-{index}",
            type=schema.ClaimType(claim_type),
            dependency=dependency,
            text=f"The demonstrated path invokes {dependency}.",
            demo_anchor=anchor,
        )
        verdict = verify_claim(submission, claim).verdict
        evidence = verdict.evidence[0]
        rows.append({
            "dependency": dependency,
            "verdict": verdict.verdict.value.upper(),
            "evidence": evidence.pointer,
            "reason": evidence.detail or "",
        })
    return rows


def _relative_entry(repo: Path, entry: str) -> str:
    path = Path(entry)
    if path.is_absolute():
        try:
            path = path.resolve().relative_to(repo.resolve())
        except ValueError:
            return entry
    return str(PurePosixPath(path.as_posix()))


def _materialize(target: str, branch: str | None, scratch: Path) -> Path:
    path = Path(target).expanduser()
    if path.is_dir():
        if branch:
            raise ReviewError("--branch applies only to a git URL")
        return path.resolve()
    if not target.startswith(URL_PREFIXES):
        raise ReviewError(f"{target} is neither a directory nor a git URL")
    git = shutil.which("git")
    if git is None:
        raise ReviewError("reviewing a URL needs git on PATH")
    destination = scratch / "repo"
    command = [git, "clone", "--depth", "1", "--quiet"]
    if branch:
        command += ["--branch", branch]
    command += ["--", target, str(destination)]
    completed = subprocess.run(
        command,
        capture_output=True,
        text=True,
        env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
        check=False,
    )
    if completed.returncode:
        raise ReviewError(f"git clone failed: {completed.stderr.strip()}")
    return destination


def _print_table(rows: list[dict[str, str]]) -> None:
    columns = ("dependency", "verdict", "evidence", "reason")
    widths = {name: max(len(name), *(len(row[name]) for row in rows)) for name in columns}
    print("  ".join(name.ljust(widths[name]) for name in columns).rstrip())
    for row in rows:
        print("  ".join(row[name].ljust(widths[name]) for name in columns).rstrip())
    print(f"\n{LEGEND}")


def _review(args: argparse.Namespace) -> int:
    with tempfile.TemporaryDirectory(prefix="0xreviewer-") as scratch:
        try:
            repo = _materialize(args.target, args.branch, Path(scratch))
        except ReviewError as error:
            print(f"0xreviewer review: {error}", file=sys.stderr)
            return 2
        rows = review_repository(
            repo, args.dep, entry=args.entry, anchor=args.anchor, claim_type=args.type
        )
    if args.json:
        print(json.dumps(rows, indent=2))
    else:
        _print_table(rows)
    return 0


def _demo(args: argparse.Namespace) -> int:
    del args
    if find_spec("hexreviewer._offline_demo") is not None:  # installed from a wheel
        return import_module("hexreviewer._offline_demo").main([])
    return _from_checkout("demo", [])


def _from_checkout(command: str, rest: list[str]) -> int:
    if not CHECKOUT:
        print(
            f"0xreviewer {command} needs a clone of the repository: git clone {REPOSITORY}"
            " and run pip install -e . inside it",
            file=sys.stderr,
        )
        return 2
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    if command == "demo":
        return import_module("experiments.offline_demo").main(rest)
    if command == "reproduce":
        return import_module("experiments.reproduce").main(rest)
    return import_module("experiments.run").main([command, *rest])


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="0xreviewer",
        description="Invocation-grounded review of claim execution mismatch (AAAI 2027).",
        epilog=f"Documentation: {REPOSITORY}",
    )
    parser.add_argument("--version", action="version", version=f"0xreviewer {package_version()}")
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    review = commands.add_parser(
        "review",
        help="check whether an entry file invokes each claimed dependency",
        description=(
            "Check whether the entry file of a repository invokes each claimed dependency. "
            "Only source code is read; nothing is executed and no model is called."
        ),
        epilog=LEGEND,
    )
    review.add_argument("target", help="repository directory or git URL")
    review.add_argument(
        "--dep",
        action="append",
        required=True,
        metavar="NAME",
        help="claimed dependency, such as openai or torch.nn (repeat for several)",
    )
    review.add_argument(
        "--entry", required=True, metavar="FILE", help="entry file, relative to the repository"
    )
    review.add_argument(
        "--anchor",
        metavar="NAME",
        help="function or method on the demonstrated path; without it the whole entry file",
    )
    review.add_argument("--type", choices=CLAIM_TYPES, default="sdk", help="claim type")
    review.add_argument("--branch", help="branch or tag to clone when TARGET is a URL")
    review.add_argument("--json", action="store_true", help="print JSON instead of a table")
    review.set_defaults(handler=_review)

    demo = commands.add_parser(
        "demo", help="offline demonstration on eight construction-known fixtures"
    )
    demo.set_defaults(handler=_demo)

    for name, summary in CHECKOUT_COMMANDS.items():
        commands.add_parser(name, help=f"{summary} (needs a clone of the repository)")
    return parser


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in CHECKOUT_COMMANDS:
        return _from_checkout(argv[0], argv[1:])
    args: Any = _parser().parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
