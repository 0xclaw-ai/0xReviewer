"""Validate and dispatch registered experiments without shell interpolation."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import importlib.util
import json
from pathlib import Path, PurePath
import subprocess
import sys

from experiments.catalog import CATALOG, ExperimentSpec


REPO_ROOT = Path(__file__).resolve().parents[1]
_BY_ID = {spec.id: spec for spec in CATALOG}


def validate_catalog(repo_root: Path = REPO_ROOT) -> list[str]:
    errors: list[str] = []
    ids = [spec.id for spec in CATALOG]
    if len(ids) != len(set(ids)):
        errors.append("duplicate experiment IDs")
    for spec in CATALOG:
        if importlib.util.find_spec(spec.module) is None:
            errors.append(f"{spec.id}: module not importable: {spec.module}")
        for source in spec.sources:
            path = PurePath(source)
            if path.is_absolute() or ".." in path.parts:
                errors.append(f"{spec.id}: non-relative source: {source}")
            elif not (repo_root / source).is_file():
                errors.append(f"{spec.id}: missing source: {source}")
        for argument in spec.arguments:
            path = PurePath(argument)
            if path.is_absolute():
                errors.append(f"{spec.id}: absolute command argument: {argument}")
    return errors


def build_command(
    spec: ExperimentSpec,
    extra: tuple[str, ...] = (),
    *,
    allow_diagnostic: bool = False,
) -> list[str]:
    if spec.status == "not_publication_eligible" and not allow_diagnostic:
        raise PermissionError(
            f"{spec.id} is diagnostic-only; pass --allow-diagnostic to run it"
        )
    return [sys.executable, "-m", spec.module, *spec.arguments, *extra]


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    list_parser = commands.add_parser("list")
    list_parser.add_argument("--json", action="store_true")
    commands.add_parser("check")
    run = commands.add_parser("run")
    run.add_argument("experiment", choices=sorted(_BY_ID))
    run.add_argument("--allow-diagnostic", action="store_true")
    run.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args, extra_arguments = parser.parse_known_args(argv)
    if args.command != "run" and extra_arguments:
        parser.error("unrecognized arguments: " + " ".join(extra_arguments))
    if args.command == "list":
        if args.json:
            print(json.dumps([asdict(spec) for spec in CATALOG], sort_keys=True))
        else:
            print("\n".join(spec.id for spec in CATALOG))
        return 0
    errors = validate_catalog()
    if errors:
        print(json.dumps({"errors": errors}, sort_keys=True))
        return 1
    if args.command == "check":
        print(json.dumps({"experiments": len(CATALOG), "status": "ok"}, sort_keys=True))
        return 0
    extra = tuple(extra_arguments)
    if extra[:1] == ("--",):
        extra = extra[1:]
    try:
        command = build_command(
            _BY_ID[args.experiment],
            extra,
            allow_diagnostic=args.allow_diagnostic,
        )
    except PermissionError as exc:
        parser.error(str(exc))
    if args.dry_run:
        print(json.dumps({"command": command}, sort_keys=True))
        return 0
    return subprocess.run(command, cwd=REPO_ROOT, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
