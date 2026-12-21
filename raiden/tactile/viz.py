"""Tactile panels in Rerun, independent of the sensor type.

Each sensor is drawn as its taxels where they physically are (from the sensor
type's ``taxel_layout`` hook), coloured by the reading above the episode's
baseline (``tactile_zeroed`` in lowdim, clipped at 0) on a fixed inferno scale
per sensor, so frames compare as the timeline is scrubbed. The sensors sit side
by side in one 2D view under ``tactile/``; each one's total reading goes to a
time series under ``tactile_total/``. A sensor type without a layout gets a bar
chart per sensor instead.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from raiden.tactile.config import DEFAULT_TYPE, sensor_type

#: Gap between sensors in the tactile view, in the layout's units (mm).
GAP = 10.0
#: The colour scale tops out at this percentile of an episode's readings ...
SCALE_PERCENTILE = 99.5
#: ... but never below this, so a sensor that is never touched stays dark.
SCALE_FLOOR = 50.0


def _frame_values(ld: dict, sensor: str) -> Optional[np.ndarray]:
    """A sensor's reading above baseline in one lowdim frame (raw if no zeroed)."""
    v = (ld.get("tactile_zeroed") or {}).get(sensor)
    if v is None:
        v = (ld.get("tactile") or {}).get(sensor)
    return None if v is None else np.clip(np.asarray(v, dtype=np.float64), 0, None)


def _inferno(values: np.ndarray, vmax: float) -> np.ndarray:
    """(n, 3) uint8 RGB for values on a 0..vmax inferno scale."""
    import cv2

    u8 = np.clip(values / vmax * 255.0, 0, 255).astype(np.uint8).reshape(-1, 1)
    return cv2.applyColorMap(u8, cv2.COLORMAP_INFERNO).reshape(-1, 3)[:, ::-1]


class TactileLogger:
    """Logs an episode's tactile data to Rerun, one lowdim frame at a time."""

    def __init__(
        self, ep_dir: Path, seq_meta: dict, lowdim_paths: Sequence[Path]
    ) -> None:
        info = seq_meta.get("tactile") or {}
        self.sensors: List[str] = list(info.get("sensors", []))
        module = sensor_type(info.get("type", DEFAULT_TYPE))

        # Colour scale per sensor, from the frames that will be shown.
        seen: Dict[str, list] = {s: [] for s in self.sensors}
        for p in lowdim_paths:
            if p.exists():
                with open(p, "rb") as f:
                    ld = pickle.load(f)
                for s in self.sensors:
                    v = _frame_values(ld, s)
                    if v is not None:
                        seen[s].append(v)
        self.vmax = {
            s: max(
                SCALE_FLOOR,
                float(np.percentile(np.concatenate(v), SCALE_PERCENTILE)) if v else 0,
            )
            for s, v in seen.items()
        }

        # Side-by-side layout, y flipped (layouts are y up, Rerun 2D is y down).
        import rerun as rr

        self.layout: Dict[str, tuple] = {}
        x0 = 0.0
        for s in self.sensors:
            lay = module.taxel_layout(Path(ep_dir), s)
            if lay is None:
                continue
            xy, radius = lay
            pos = np.asarray(xy, dtype=np.float32).copy()
            pos[:, 1] = -pos[:, 1]
            pos -= pos.min(axis=0)
            pos[:, 0] += x0
            width = float(pos[:, 0].max() - x0)
            self.layout[s] = (pos, float(radius))
            rr.log(
                f"tactile/{s}/label",
                rr.Points2D([[x0 + width / 2, -2 * radius]], labels=[s], radii=0.01),
                static=True,
            )
            x0 += width + GAP

    def log_frame(self, ld: dict) -> None:
        """Log one lowdim frame's tactile readings (call after rr.set_time)."""
        import rerun as rr

        for s in self.sensors:
            v = _frame_values(ld, s)
            if v is None:
                continue
            if s in self.layout:
                pos, radius = self.layout[s]
                rr.log(
                    f"tactile/{s}/taxels",
                    rr.Points2D(pos, colors=_inferno(v, self.vmax[s]), radii=radius),
                )
            else:
                rr.log(f"tactile/{s}", rr.BarChart(v))
            rr.log(f"tactile_total/{s}", rr.Scalars(float(v.sum())))
