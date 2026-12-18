"""The 0xreviewer command: review, demo, the checkout-only commands and the packaging config."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import tomllib

import pytest

from hexreviewer import cli

ROOT = Path(__file__).resolve().parents[1]
APP = """import openai
import torch


def main():
    client = openai.OpenAI()
    return client.models.list()
"""


def review(capsys, *args: str) -> list[dict[str, str]]:
    assert cli.main(["review", *args, "--json"]) == 0
    return json.loads(capsys.readouterr().out)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    (tmp_path / "app.py").write_text(APP, encoding="utf-8")
    return tmp_path


def test_review_separates_invoked_and_unused_dependencies(repo, capsys):
    rows = review(capsys, str(repo), "--dep", "openai", "--dep", "torch", "--entry", "app.py")
    assert [(row["dependency"], row["verdict"]) for row in rows] == [
        ("openai", "SUP"),
        ("torch", "CEM"),
    ]
    assert rows[0]["evidence"] == "app.py:6"


def test_review_binds_an_anchor_and_fails_closed_without_one(repo, capsys):
    anchored = review(capsys, str(repo), "--dep", "openai", "--entry", "./app.py", "--anchor", "main")
    assert anchored[0]["verdict"] == "SUP"
    missing = review(capsys, str(repo), "--dep", "openai", "--entry", "app.py", "--anchor", "nope")
    assert missing[0]["verdict"] == "INC"
    absent = review(capsys, str(repo), "--dep", "openai", "--entry", "missing.py")
    assert absent[0]["verdict"] == "INC"


def test_review_prints_a_table_with_the_legend(repo, capsys):
    assert cli.main(["review", str(repo), "--dep", "torch", "--entry", "app.py"]) == 0
    out = capsys.readouterr().out
    assert "torch" in out and "CEM" in out and cli.LEGEND in out


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_review_clones_a_git_url(repo, capsys):
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    subprocess.run([*git[:3], "init", "-q"], check=True)
    subprocess.run([*git, "add", "app.py"], check=True)
    subprocess.run([*git, "commit", "-q", "-m", "app"], check=True)
    rows = review(capsys, repo.as_uri(), "--dep", "openai", "--entry", "app.py")
    assert rows[0]["verdict"] == "SUP"


def test_review_rejects_an_unreadable_target(tmp_path, capsys):
    assert cli.main(["review", str(tmp_path / "nope"), "--dep", "x", "--entry", "a.py"]) == 2
    assert "neither a directory nor a git URL" in capsys.readouterr().err


def test_demo_reproduces_the_offline_mechanism(capsys):
    assert cli.main(["demo"]) == 0
    assert "detector plus admitted probe: 8/8" in capsys.readouterr().out


def test_checkout_commands_explain_how_to_get_the_data(monkeypatch, capsys):
    monkeypatch.setattr(cli, "CHECKOUT", False)
    for command in ("reproduce", "list", "check", "run"):
        assert cli.main([command]) == 2
        assert "git clone https://github.com/0xclaw-ai/0xReviewer" in capsys.readouterr().err


def test_checkout_commands_run_from_a_clone(capsys):
    assert cli.main(["check"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "ok"


def test_version_names_the_command(capsys):
    with pytest.raises(SystemExit) as raised:
        cli.main(["--version"])
    assert raised.value.code == 0
    assert capsys.readouterr().out.startswith("0xreviewer ")


def test_packaging_points_at_the_cli_and_ships_the_demo():
    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert config["project"]["scripts"] == {"0xreviewer": "hexreviewer.cli:main"}
    wheel = config["tool"]["hatch"]["build"]["targets"]["wheel"]
    assert wheel["packages"] == ["0xreviewer", "hexreviewer"]
    for source, target in wheel["force-include"].items():
        assert (ROOT / source).is_file() and target.startswith("hexreviewer/")
