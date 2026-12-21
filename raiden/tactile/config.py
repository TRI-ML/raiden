"""``~/.config/raiden/tactile.json`` and the registry of tactile sensor types.

Tactile is off unless tactile.json exists. Its ``"type"`` picks the sensor type
(``"opentac"`` when absent); everything else in the file belongs to that type,
except ``"sensors"``, which every type uses: {sensor name: device}.

Adding a sensor type: create ``raiden/tactile/<type>/`` whose package provides

- ``make_sensors(config, config_path)``: a :class:`~raiden.tactile.base.TactileSensors`
  for the parsed tactile.json, not yet opened;
- ``find_devices()``: the devices plugged in, as the strings ``"sensors"`` maps
  names to (raise :class:`~raiden.tactile.base.TactileError` when there are none);
- ``list_devices()``: print them for the user; return a process exit code;
- ``open_viewer(sensors, title)``: a live window fed by the sensors' live frames,
  with ``set_status(text, baselines)``, ``label_tactile(sensor, label)``,
  ``episode_started(label, baselines)``, ``episode_stopped()``,
  ``offer_tactile(msg)`` and ``close()``, or None when there is none;
- ``load_takes(rec_path, rec_meta)``: an episode's files as takes (see
  :mod:`~raiden.tactile.base`), frame times on the reference camera's clock;
- ``write_streams(seq_dir, takes)``: the full-rate copy ``rd convert`` keeps under
  ``seq_dir/tactile/``;
- ``taxel_layout(seq_dir, sensor)``: ``(xy, radius)``, each taxel's position (n, 2)
  and a drawing radius for the viewer, or None to show a bar chart;

then add it to :data:`SENSOR_TYPES`.
"""

from __future__ import annotations

import importlib
import json
from pathlib import Path
from types import ModuleType
from typing import Optional

from raiden._config import TACTILE_CONFIG
from raiden.tactile.base import TactileError, TactileSensors

#: Sensor type -> the package that implements it.
SENSOR_TYPES = {"opentac": "raiden.tactile.opentac"}
#: Type used when tactile.json has no ``"type"``.
DEFAULT_TYPE = "opentac"


def sensor_type(kind: str) -> ModuleType:
    """The package that implements sensor type ``kind``."""
    if kind not in SENSOR_TYPES:
        raise TactileError(
            f"unknown tactile sensor type {kind!r}; known: {', '.join(SENSOR_TYPES)}"
        )
    return importlib.import_module(SENSOR_TYPES[kind])


def load_tactile_config(path: str = TACTILE_CONFIG) -> Optional[dict]:
    """The tactile config, or None when the file does not exist (tactile off).

    ``"type"`` is filled in with :data:`DEFAULT_TYPE` when absent.
    """
    p = Path(path).expanduser()
    if not p.exists():
        return None
    with open(p) as f:
        cfg = json.load(f)
    if not cfg.get("sensors"):
        raise TactileError(f"{p}: no sensors listed")
    cfg.setdefault("type", DEFAULT_TYPE)
    sensor_type(cfg["type"])  # fail early on an unknown type
    return cfg


def make_tactile_sensors(config: dict, config_path: str) -> TactileSensors:
    """The sensors described by a parsed tactile.json, not yet opened."""
    return sensor_type(config.get("type", DEFAULT_TYPE)).make_sensors(
        config, config_path
    )
