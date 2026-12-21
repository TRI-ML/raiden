"""A recording's tactile data, independent of the sensor type.

The episode's ``metadata.json["tactile"]["type"]`` picks the sensor type
(``"opentac"`` for episodes recorded before types existed), which loads its files
into takes (see :mod:`raiden.tactile.base`) and writes the full-rate streams.
This module puts the takes on the camera frames and builds the per-frame lowdim
fields.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from raiden.tactile.config import DEFAULT_TYPE, sensor_type


def episode_type(rec_meta: dict) -> str:
    """The sensor type an episode was recorded with."""
    return (rec_meta.get("tactile") or {}).get("type", DEFAULT_TYPE)


def load_takes(rec_path: Path, rec_meta: dict) -> Dict[str, dict]:
    """Each sensor's take, frame times on the reference camera's clock; empty when
    the episode has no tactile data."""
    if not (Path(rec_path) / "tactile").is_dir():
        return {}
    return sensor_type(episode_type(rec_meta)).load_takes(Path(rec_path), rec_meta)


def write_streams(seq_dir: Path, takes: Dict[str, dict], rec_meta: dict) -> None:
    """Full-rate copy of every take under ``seq_dir/tactile/``, in the type's format."""
    sensor_type(episode_type(rec_meta)).write_streams(Path(seq_dir), takes)


def align_tactile(takes: Dict[str, dict], ref_ts) -> Dict[str, dict]:
    """For every camera frame time, each sensor's latest frame at or before it.

    Args:
        takes: {sensor: take} as a sensor type loads them (see
            :mod:`raiden.tactile.base`).
        ref_ts: Camera frame times (ns, the reference camera's clock).

    Returns:
        {sensor: {"raw", "zeroed", "shear": the take's arrays at each camera
        frame ("zeroed"/"shear" None when the take has none), "age_ms": (n_frames,)
        float32, how old that tactile frame was at the camera frame}}.

    Nearest-previous rather than interpolation keeps the readings as the sensor
    gave them. Camera frames before a sensor's first frame get its first frame,
    with a negative ``age_ms``.
    """
    import numpy as np

    ref = np.asarray(ref_ts, dtype=np.float64)
    out: Dict[str, dict] = {}
    for name, take in takes.items():
        t = take["t_ns"]
        idx = np.searchsorted(t, ref, side="right") - 1
        idx = np.clip(idx, 0, len(t) - 1)
        zeroed, shear = take.get("zeroed"), take.get("shear")
        out[name] = dict(
            raw=take["raw"][idx],
            zeroed=None if zeroed is None else zeroed[idx],
            shear=None if shear is None else shear[idx],
            age_ms=((ref - t[idx]) / 1e6).astype(np.float32),
        )
    return out


def frame_fields(aligned: Dict[str, dict], i: int) -> Dict[str, Any]:
    """The tactile keys of lowdim frame ``i``, from :func:`align_tactile`'s output.

    ``tactile``, ``tactile_zeroed``, ``tactile_shear``: {sensor: the take's array at
    this frame} (sensors without zeroed or shear data are left out of those);
    ``tactile_age_ms``: {sensor: how old that tactile frame was, ms}.
    """
    return {
        "tactile": {n: a["raw"][i] for n, a in aligned.items()},
        "tactile_zeroed": {
            n: a["zeroed"][i] for n, a in aligned.items() if a["zeroed"] is not None
        },
        "tactile_shear": {
            n: a["shear"][i] for n, a in aligned.items() if a["shear"] is not None
        },
        "tactile_age_ms": {n: float(a["age_ms"][i]) for n, a in aligned.items()},
    }
