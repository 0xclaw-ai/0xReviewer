from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path


def _install_windows_pycg_alias() -> None:
    """Alias the upstream wheel's Windows package spelling without changing Scalpel."""
    import PyCG

    sys.modules["pycg"] = PyCG
    for name in ("formats", "machinery", "processing", "utils", "pycg"):
        sys.modules[f"pycg.{name}"] = importlib.import_module(f"PyCG.{name}")


def _serialise_graph(graph: dict[str, set[str]]) -> dict[str, list[str]]:
    return {key: sorted(values) for key, values in sorted(graph.items())}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, action="append")
    parser.add_argument("--package-root", required=True)
    args = parser.parse_args()

    try:
        _install_windows_pycg_alias()
        from scalpel.call_graph.pycg import CallGraphGenerator

        sources = [str(Path(value).resolve()) for value in args.source]
        package = str(Path(args.package_root).resolve())
        generator = CallGraphGenerator(sources, package, -1, "call-graph")
        generator.analyze()
        graph = _serialise_graph(generator.output())
        external = generator.output_external_mods()
        payload = {
            "ok": True,
            "graph": graph,
            "external_modules": sorted(external),
            "sources": [Path(source).name for source in sources],
        }
    except Exception as exc:  # upstream failures are data, not negative predictions
        payload = {
            "ok": False,
            "error_type": type(exc).__name__,
            "error": str(exc)[:2000],
        }
    print(json.dumps(payload, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
