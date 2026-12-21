"""Tests for tactile.json loading and the sensor-type registry.

WHY THIS EXISTS: rd record, rd identify_tactile and rd list_tactile pick the
sensor type from tactile.json. A missing file must mean "no tactile", an old file
without "type" must keep meaning OpenTac, and a typo in "type" must fail at
startup rather than in the middle of a session.

Run with::

    uv run pytest tests/tactile/test_config.py
"""

import json

import pytest

from raiden.tactile import config
from raiden.tactile.base import TactileError, TactileSensors


def write(tmp_path, cfg):
    path = tmp_path / "tactile.json"
    path.write_text(json.dumps(cfg))
    return str(path)


def test_missing_config_means_tactile_off(tmp_path):
    assert config.load_tactile_config(str(tmp_path / "tactile.json")) is None


def test_config_without_sensors_is_an_error(tmp_path):
    with pytest.raises(TactileError, match="no sensors"):
        config.load_tactile_config(write(tmp_path, {"sensors": {}}))


def test_type_defaults_to_opentac(tmp_path):
    cfg = config.load_tactile_config(write(tmp_path, {"sensors": {"a": "/dev/x"}}))
    assert cfg["type"] == "opentac"


def test_unknown_type_fails_early(tmp_path):
    path = write(tmp_path, {"type": "nope", "sensors": {"a": "/dev/x"}})
    with pytest.raises(TactileError, match="unknown tactile sensor type 'nope'"):
        config.load_tactile_config(path)


def test_every_registered_type_provides_the_hooks():
    for kind in config.SENSOR_TYPES:
        module = config.sensor_type(kind)
        hooks = (
            "make_sensors",
            "find_devices",
            "list_devices",
            "open_viewer",
            "load_takes",
            "write_streams",
            "taxel_layout",
        )
        for hook in hooks:
            assert callable(getattr(module, hook, None)), f"{kind} lacks {hook}"


def test_make_tactile_sensors_builds_the_configured_type(tmp_path):
    cfg = {"type": "opentac", "sensors": {"a": "/dev/x"}}
    sensors = config.make_tactile_sensors(cfg, write(tmp_path, cfg))
    assert isinstance(sensors, TactileSensors)
    assert sensors.kind == "opentac"
