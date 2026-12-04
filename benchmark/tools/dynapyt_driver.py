from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--entry", required=True)
    parser.add_argument("--timeout", type=float, default=20.0)
    args = parser.parse_args()
    entry = Path(args.entry).resolve()
    command = [
        sys.executable,
        "-m",
        "dynapyt.run_analysis",
        "--entry",
        entry.name,
        "--analysis",
        "dynapyt.analyses.CallGraph.CallGraph",
    ]
    env = {
        key: os.environ[key]
        for key in ("SYSTEMROOT", "WINDIR", "COMSPEC", "TEMP", "TMP", "SystemDrive")
        if key in os.environ
    }
    env["PATH"] = str(Path(sys.executable).parent)
    try:
        completed = subprocess.run(
            command,
            cwd=entry.parent,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=args.timeout,
            check=False,
        )
        graph_path = entry.parent / "dynapyt.json"
        graph = None
        if graph_path.is_file():
            try:
                graph = json.loads(graph_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                graph = None
        payload = {
            "ok": completed.returncode == 0 and graph is not None,
            "returncode": completed.returncode,
            "graph": graph,
            "stdout": completed.stdout[-2000:],
            "stderr": completed.stderr[-4000:],
            "trace_complete": completed.returncode == 0,
        }
    except subprocess.TimeoutExpired as exc:
        payload = {
            "ok": False,
            "returncode": None,
            "graph": None,
            "stdout": (exc.stdout or "")[-2000:],
            "stderr": (exc.stderr or "")[-4000:],
            "trace_complete": False,
            "error": "timeout",
        }
    print(json.dumps(payload, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
