"""Check plugin routing and installation without touching a user's plugin cache."""
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[1]
UNITS = {p["id"]: p for p in yaml.safe_load(
    (ROOT / "catalog/plugins.yaml").read_text(encoding="utf-8"))["plugins"]}


def test_marketplace_and_plugin_ownership():
    market = json.loads((ROOT / ".claude-plugin/marketplace.json").read_text(encoding="utf-8"))
    assert market["name"] == "agentloop"
    assert [entry["name"] for entry in market["plugins"]] == list(UNITS)
    for entry in market["plugins"]:
        unit = UNITS[entry["name"]]
        manifest = ROOT / entry["source"] / ".claude-plugin/plugin.json"
        plugin = json.loads(manifest.read_text(encoding="utf-8"))
        assert (plugin["name"], plugin["version"]) == (unit["id"], entry["version"])
        if unit["install"]["unit"] == "core":
            assert unit["skills"] == ["ecosystem-routing"]
        else:
            assert sorted(plugin["skills"]) == sorted("./skills/" + name for name in unit["skills"])
        for platform in ("claude", "codex"):
            assert unit["install"]["install_hint"][platform].endswith(unit["id"] + "@agentloop")


@pytest.fixture
def checkout(tmp_path):
    if os.name == "nt":
        pytest.skip("Unix installer test")
    for name in ("catalog", "skills"):
        (tmp_path / name).symlink_to(ROOT / name, target_is_directory=True)
    (tmp_path / "tools").mkdir()
    shutil.copy(ROOT / "tools/install-unit.py", tmp_path / "tools")
    shutil.copy(ROOT / "install.sh", tmp_path)
    python = tmp_path / "python3"
    python.write_text(f'#!/bin/sh\nexec {shlex.quote(sys.executable)} "$@"\n', encoding="utf-8")
    python.chmod(0o755)
    for client in ("claude", "codex", "dsh"):
        stub = tmp_path / client
        stub.write_text('#!/bin/sh\necho "${0##*/} $*" >> calls\n', encoding="utf-8")
        stub.chmod(0o755)

    def run(*args, check=True):
        env = dict(os.environ, PATH=str(tmp_path) + os.pathsep + os.environ["PATH"])
        return subprocess.run(["bash", "install.sh", *args], cwd=tmp_path, env=env,
                              capture_output=True, text=True, check=check)
    return run


def test_only_core_by_default(checkout, tmp_path):
    checkout("claude-code")
    assert (tmp_path / "calls").read_text().splitlines() == [
        f"claude plugin marketplace add {tmp_path.resolve()}",
        "claude plugin install agentloop@agentloop",
    ]
    assert not (tmp_path / "plugins").exists()


def test_install_only_selected_skills(checkout, tmp_path):
    checkout("codex", "inference-model-optimize", "ops", "ops")
    assert (tmp_path / "calls").read_text().splitlines()[1:] == [
        "codex plugin add agentloop@agentloop",
        "codex plugin add inference-model-optimize@agentloop",
        "codex plugin add ops@agentloop",
    ]
    for name in ("ops", "inference-model-optimize"):
        view = tmp_path / "plugins" / name / "skills"
        assert sorted(d.name for d in view.iterdir()) == sorted(UNITS[name]["skills"])
        assert all((d / "SKILL.md").is_file() for d in view.iterdir())


def test_all_dsh_skills(checkout, tmp_path):
    checkout("dsh", "all")
    projected = tmp_path / ".dsh/skills"
    assert sorted(p.name for p in projected.iterdir()) == sorted(
        skill for unit in UNITS.values() for skill in unit["skills"])
    assert not (tmp_path / "calls").exists()


def test_unknown_plugin_fails_before_changes(checkout, tmp_path):
    result = checkout("codex", "ops", "missing-unit", check=False)
    assert result.returncode != 0 and "missing-unit" in result.stderr
    assert not (tmp_path / "plugins").exists()
    assert not (tmp_path / "calls").exists()
