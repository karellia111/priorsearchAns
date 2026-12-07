"""A small synthetic research repository and the model-free `hash` encoder."""

from __future__ import annotations

from pathlib import Path

import pytest

from priorsearch import settings as settings_mod

FILES = {
    "README.md": "# Lab\nResearch notes for the lab.\n",
    "baseline/README.md": "# Baseline model\nLinear baseline on the sales panel. Result: beaten by seasonal naive.\n",
    "baseline/run.py": '"""Baseline fit."""\nprint("baseline")\n',
    "research/soil_moisture/NOTES.md": "# Soil moisture\nSensor drift after rain; recalibrate with a dry reference.\n",
    "research/reaction_time/RESULT.md": "# Reaction time\nCaffeine shortens reaction time in the morning.\n",
    "research/reaction_time_holdout/data.md": "sealed holdout rows reaction time\n",
    "docs/soil_moisture_spec.md": "# Soil moisture spec\nCalibration threshold rules.\n",
    "logs/attempts.jsonl": (
        '{"topic": "soil_moisture", "note": "dry reference recalibration tried"}\n'
        '\n{"topic": "pricing", "note": "price test"}\n'
    ),
    ".env": "SECRET=never-indexed\n",
    "node_modules/pkg/README.md": "# vendored\n",
}

SETTINGS = """
[index]
lines = [{ glob = "logs/*.jsonl", kind = "attempt" }]
[topics]
roots = ["*", "research/*"]
spec_glob = "docs/{name}_*.md"
[model]
name = "hash"
"""


def make_repo(root: Path, files: dict[str, str] | None = None, settings_text: str = SETTINGS) -> Path:
    for relative, text in (files or FILES).items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    (root / settings_mod.SETTINGS_FILE).write_text(settings_text, encoding="utf-8")
    return root


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    return make_repo(tmp_path / "lab")


@pytest.fixture
def settings(repo: Path) -> settings_mod.Settings:
    return settings_mod.load(repo)
