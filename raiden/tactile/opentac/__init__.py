"""OpenTac tactile sensors (``"type": "opentac"`` in tactile.json, the default).

- :mod:`.sensors`: :class:`~.sensors.OpenTacSensors`, the sidecar client, and
  finding the boards
- :mod:`.sidecar`: reads the boards in its own process (started by
  :mod:`.sensors`); never imported by raiden
- :mod:`.data`: loads the recorded takes (HDR decode, zeroing, shear) and writes
  the full-rate streams ``rd convert`` keeps
- :mod:`.preview`: the live window (needs matplotlib)

The functions below are the hooks :mod:`raiden.tactile.config` calls.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

from raiden.tactile.opentac.data import load_tactile_takes, write_tactile_streams
from raiden.tactile.opentac.sensors import OpenTacSensors, find_boards, list_boards

#: ``rd convert``: load an episode's takes / write the full-rate streams.
load_takes = load_tactile_takes
write_streams = write_tactile_streams


def make_sensors(config: dict, config_path: str) -> OpenTacSensors:
    """The OpenTac boards in a parsed tactile.json, not yet opened."""
    return OpenTacSensors(dict(config), config_path)


def find_devices() -> List[str]:
    """By-id paths of the boards plugged in."""
    return find_boards()


def list_devices() -> int:
    """Print the boards plugged in; return a process exit code."""
    return list_boards()


def taxel_layout(seq_dir: Path, sensor: str) -> Optional[Tuple[object, float]]:
    """Where each taxel is (mm, manifest ``pixels`` order) and a drawing radius,
    from the converted stream ``seq_dir/tactile/<sensor>.npz``."""
    import numpy as np

    path = Path(seq_dir) / "tactile" / f"{sensor}.npz"
    if not path.exists():
        return None
    with np.load(path) as z:
        if "xy" not in z.files:
            return None
        xy = np.asarray(z["xy"], dtype=np.float32)
        wh = np.asarray(z["taxel_wh"]) if "taxel_wh" in z.files else np.array([2.0])
    return xy, float(np.min(wh)) / 2


def open_viewer(sensors: OpenTacSensors, title: str) -> Optional[object]:
    """A live window showing every pad, or None if it cannot open."""
    try:
        from raiden.tactile.opentac.preview import LivePreview

        return LivePreview([], [], tactile=sensors, title=title, robot=False)
    except Exception as exc:
        print(f"  Warning: live tactile window not available ({exc})")
        return None
