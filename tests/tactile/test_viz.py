"""Tests for the tactile panels in rd visualize (raiden.tactile.viz).

WHY THIS EXISTS: the panels are how an operator checks a converted episode's
tactile data. Pads must not be drawn on top of each other, an untouched pad must
not be scaled up until its noise looks like contact, and a pad without a layout
must still show something.

Run with::

    uv run pytest tests/tactile/test_viz.py
"""

import pickle

import numpy as np
import rerun as rr

from raiden.tactile import viz

N_TAXELS = 4
XY = np.array([[0, 0], [3, 0], [0, 3], [3, 3]], dtype=np.float32)  # mm


def make_episode(tmp_path, pressed_value):
    ep = tmp_path / "0000"
    (ep / "lowdim").mkdir(parents=True)
    (ep / "tactile").mkdir()
    for name in ("a", "b"):
        np.savez(ep / "tactile" / f"{name}.npz", xy=XY, taxel_wh=np.array([3.0, 3.0]))
    paths = []
    for i in range(5):
        ld = {
            "tactile_zeroed": {
                "a": np.full(N_TAXELS, pressed_value * i, np.int32),
                "b": np.zeros(N_TAXELS, np.int32),  # never touched
            }
        }
        p = ep / "lowdim" / f"{i:010d}.pkl"
        p.write_bytes(pickle.dumps(ld))
        paths.append(p)
    meta = {"tactile": {"type": "opentac", "sensors": ["a", "b"]}}
    return ep, meta, paths


def test_pads_side_by_side_and_scaled(tmp_path):
    rr.init("test_viz")
    rr.memory_recording()
    ep, meta, paths = make_episode(tmp_path, pressed_value=500)
    log = viz.TactileLogger(ep, meta, paths)
    (pos_a, r_a), (pos_b, _) = log.layout["a"], log.layout["b"]
    assert r_a == 1.5
    assert pos_b[:, 0].min() >= pos_a[:, 0].max() + viz.GAP  # no overlap
    assert log.vmax["a"] > 1000  # scaled to the presses
    assert log.vmax["b"] == viz.SCALE_FLOOR  # untouched pad stays dark
    for p in paths:
        log.log_frame(pickle.loads(p.read_bytes()))


def test_sensor_without_layout_falls_back_to_a_bar_chart(tmp_path, monkeypatch):
    rr.init("test_viz_bars")
    rr.memory_recording()
    ep, meta, paths = make_episode(tmp_path, pressed_value=100)
    monkeypatch.setattr(
        "raiden.tactile.opentac.taxel_layout", lambda seq_dir, sensor: None
    )
    log = viz.TactileLogger(ep, meta, paths)
    assert log.layout == {}
    log.log_frame(pickle.loads(paths[-1].read_bytes()))  # logs bar charts
