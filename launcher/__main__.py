"""Entry point for the 0xreviewer command.

    0xreviewer reproduce [--quick] [--only SECTION ...]   recompute every number in the paper
    0xreviewer demo                                       offline mechanism demonstration
    0xreviewer list | check | run EXPERIMENT [-- ARGS]    the registered experiment catalog

Python cannot spell `import 0xreviewer` because `0x` starts a hexadecimal literal, so the
package is loaded with importlib, and the experiment scripts live next to it in the checkout.
"""

from __future__ import annotations

from importlib import import_module
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
COMMANDS = {
    "reproduce": "experiments.reproduce",
    "demo": "experiments.offline_demo",
}


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not (ROOT / "experiments" / "reproduce.py").is_file():
        print(
            "0xreviewer runs from a checkout: git clone https://github.com/0xclaw-ai/0xReviewer"
            " and run pip install -e . inside it",
            file=sys.stderr,
        )
        return 2
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    if argv and argv[0] in COMMANDS:
        return import_module(COMMANDS[argv[0]]).main(argv[1:])
    return import_module("experiments.run").main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
