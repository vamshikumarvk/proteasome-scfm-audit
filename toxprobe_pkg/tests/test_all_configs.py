"""Every YAML in configs/ must load. Previously only default.yaml was exercised, which is
why tahoe100m.yaml was never loadable. If a config has fields the dataclasses do not
read, fix the YAML, not the dataclasses."""
import pathlib

import pytest

from toxprobe.config import Config

CONFIG_DIR = pathlib.Path(__file__).resolve().parents[2] / "configs"
CONFIGS = sorted(CONFIG_DIR.glob("*.yaml"))


def test_configs_found():
    assert CONFIGS, f"no configs under {CONFIG_DIR}"


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.name)
def test_config_loads(path):
    cfg = Config.load(path)
    assert cfg is not None
