"""Shared test configuration built without machine-local files."""

import json
from pathlib import Path
import tomllib

import pytest


@pytest.fixture
def checkpoint_site(tmp_path):
    """Use the tracked site settings with a shorter scratch path for Unix sockets."""
    site = Path(__file__).resolve().parents[1] / "config.toml"
    text = site.read_text()
    settings = tomllib.loads(text)
    data_root = str((site.parent / settings["data_root"]).resolve())
    path = tmp_path / "checkpoint-site.toml"
    for key, value in {"data_root": data_root, "scratch_root": "/dev/shm/apa"}.items():
        text = text.replace(f"{key} = {json.dumps(settings[key])}", f"{key} = {json.dumps(value)}", 1)
    path.write_text(text)
    return path
