from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path
from typing import Any

from benchmark.checker_common import canonical_sha256, sha256_file, write_json


def _inspect(python: Path, packages: list[str]) -> dict[str, Any]:
    code = (
        "import importlib.metadata as m,json,platform,sys;"
        f"names={packages!r};"
        "print(json.dumps({'executable':sys.executable,'python':platform.python_version(),"
        "'packages':{n:(m.version(n) if any(d.metadata['Name'].casefold()==n.casefold() "
        "for d in m.distributions()) else None) for n in names}},sort_keys=True))"
    )
    completed = subprocess.run(
        [str(python), "-c", code],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
        check=False,
    )
    if completed.returncode != 0:
        raise ValueError(f"environment inspection failed: {python}: {completed.stderr}")
    return json.loads(completed.stdout)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(Path(__file__).resolve().parent))
    parser.add_argument("--scalpel-python", default=os.getenv("SCALPEL_PYTHON"))
    parser.add_argument("--dynapyt-python", default=os.getenv("DYNAPYT_PYTHON"))
    parser.add_argument("--r2e-python", default=os.getenv("R2E_PYTHON"))
    args = parser.parse_args()
    missing = [
        name
        for name, value in (
            ("--scalpel-python/SCALPEL_PYTHON", args.scalpel_python),
            ("--dynapyt-python/DYNAPYT_PYTHON", args.dynapyt_python),
            ("--r2e-python/R2E_PYTHON", args.r2e_python),
        )
        if not value
    ]
    if missing:
        parser.error("missing interpreter configuration: " + ", ".join(missing))
    root = Path(args.root).resolve()
    payload = {
        "schema_version": "0xreviewer-packaged-checker-environment-v1",
        "environments": {
            "scalpel-baseline": _inspect(
                Path(args.scalpel_python),
                ["Scalpel", "PyCG", "typed-ast", "typeshed-client"],
            ),
            "hexreviewer-dynapyt": _inspect(
                Path(args.dynapyt_python), ["DynaPyt"]
            ),
            "r2e-baseline": _inspect(
                Path(args.r2e_python), ["r2e", "r2e_test_server", "openai"]
            ),
        },
        "source_revisions": {
            "scalpel": "dd48ba0cb1d4b252439849856caee8d878b6206e",
            "r2e": "bcbed156711bb939de14aa46b27eee15073f5272",
        },
        "docker": {
            "r2e_repoexec_image": "0xreviewer-r2e-repoexec@sha256:d35e5d68bd0362dd50ce4fbfab3060f1896d10b1294571451bd0a8276cc3cffa",
            "dockerfile_sha256": sha256_file(
                root / "docker" / "R2ERepoExec.Dockerfile"
            ),
        },
        "auditor_sha256": sha256_file(Path(__file__)),
    }
    payload["receipt_sha256"] = canonical_sha256(payload)
    write_json(root / "results" / "PACKAGED_CHECKER_ENVIRONMENT.json", payload)
    print(json.dumps(payload, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
