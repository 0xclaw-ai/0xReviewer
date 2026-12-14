#!/usr/bin/env bash
# Install the built wheel into a fresh virtual environment, away from the checkout, and run the
# 0xreviewer command the way a pip user would. Usage: smoke_test_wheel.sh [DIST_DIR]
set -euo pipefail

dist="$(cd "${1:-dist}" && pwd)"
work="$(mktemp -d)"
python -m venv "$work/venv"
bin="$work/venv/bin"
[ -d "$bin" ] || bin="$work/venv/Scripts"  # Windows layout
"$bin/python" -m pip install --quiet "$dist"/*.whl
cd "$work"
reviewer="$bin/0xreviewer"

"$reviewer" --version

"$reviewer" demo | tee demo.txt
grep -q "detector plus admitted probe: 8/8" demo.txt

mkdir app
cat > app/app.py <<'PY'
import openai
import torch


def main():
    client = openai.OpenAI()
    return client.models.list()
PY
"$reviewer" review app --dep openai --dep torch --entry app.py --json | tee review.json
"$bin/python" - <<'PY'
import json

rows = json.load(open("review.json", encoding="utf-8"))
verdicts = [(row["dependency"], row["verdict"]) for row in rows]
assert verdicts == [("openai", "SUP"), ("torch", "CEM")], verdicts
PY

if "$reviewer" reproduce > /dev/null 2>&1; then
    echo "reproduce ran without a clone of the repository" >&2
    exit 1
fi
echo "wheel smoke test passed"
