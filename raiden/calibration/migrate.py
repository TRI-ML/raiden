"""Correct the calibration snapshots of already-recorded episodes (what digital twins and the converter read).

Every recording copies ``~/.config/raiden/calibration_results.json`` at record time. Those snapshots carry three
problems (station check 2026-11-08, training spec yam_mt9x200_rgbclean_v1):
  1. poses are in the calibration model's base frame, 10.0 mm above the one Raiden's FK uses (``base_frame.py``);
  2. static cameras and the bimanual transform were re-solved by autocal every session and scatter by up to
     9 cm / 8 deg on taro and russet with no camera motion (one russet snapshot has a broken bimanual transform);
  3. the wrist hand-eyes are one-shot solves, 7-31 px / 1.4-4 deg off at other poses.
(1) is fixed for every snapshot by ``to_runtime``. (2) and (3) need a per-station reference: ``--static`` (a
calibration file whose static cameras + bimanual transform are the station's best placement, e.g. the robot-refined
or consensus solve for that placement period) and ``--wrist`` (a file with multi-pose hand-eyes,
``wrist_multipose.py``). Snapshots whose static cameras sit farther than ``--moved-mm`` from the reference are left
on their own (converted) values and listed: those need a look (a real move, or a failed solve).
"Farther" is measured on the work area: how far table points between the arms move.

  python -m raiden.calibration.migrate <snapshot.json | recording dir> ... [--static REF.json] [--wrist WRIST.json]
                                       [--moved-mm 30] [--suffix _v2] [--dry-run]
Never overwrites a snapshot: writes ``calibration_results<suffix>.json`` beside it, with ``migration`` provenance.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
from typing import List, Optional

import numpy as np

from raiden.calibration.base_frame import (
    RUNTIME,
    _put,
    camera_in_left,
    right_in_left,
    stamp,
    to_runtime,
)


# table points between and in front of the arms (left base frame): a camera "moved" if they move by more than
# --moved-mm when mapped with the snapshot's pose instead of the reference's (camera-centre distance over-flags far
# cameras, where a small rotation moves the centre a lot and the work area little)
_GRID = np.array(
    [
        [x, y, 0.0, 1.0]
        for x in np.linspace(0.15, 0.55, 9)
        for y in np.linspace(-0.55, -0.05, 11)
    ]
)


def work_area_shift_mm(T_a: np.ndarray, T_b: np.ndarray) -> float:
    pc = (np.linalg.inv(T_b) @ _GRID.T).T
    return float(
        np.median(np.linalg.norm((T_a @ pc.T).T[:, :3] - _GRID[:, :3], axis=1)) * 1000
    )


def migrate(
    cal: dict,
    static_ref: Optional[dict] = None,
    wrist_ref: Optional[dict] = None,
    moved_mm: float = 30.0,
) -> dict:
    out = to_runtime(cal)
    notes = {
        "base_frame": "converted to runtime frame"
        if cal.get("base_frame") != RUNTIME
        else "already runtime"
    }
    if static_ref is not None:
        ref = to_runtime(static_ref)
        moved, pinned = [], []
        for name, c in out.get("cameras", {}).items():
            if c.get("hand_eye_calibration") or not c.get("extrinsics"):
                continue
            T_now, T_ref = camera_in_left(out, name), camera_in_left(ref, name)
            if T_now is None or T_ref is None:
                continue
            d = work_area_shift_mm(T_now, T_ref)
            if d > moved_mm:
                moved.append({"camera": name, "mm": round(d, 1)})
                continue
            _put(c["extrinsics"], T_ref)
            pinned.append({"camera": name, "was_mm": round(d, 1)})
        T_rl = right_in_left(ref)
        if T_rl is not None and pinned:
            out.setdefault("bimanual_transform", {})["right_base_to_left_base"] = (
                np.linalg.inv(T_rl).tolist()
            )
            out["bimanual_transform"]["translation_m_right_base_in_left_base"] = T_rl[
                :3, 3
            ].tolist()
        notes["static"] = {"pinned": pinned, "left_as_recorded_moved": moved}
    if wrist_ref is not None:
        ref = to_runtime(wrist_ref)
        done = []
        for name, c in ref.get("cameras", {}).items():
            if c.get("hand_eye_calibration") and name in out.get("cameras", {}):
                out["cameras"][name]["hand_eye_calibration"] = copy.deepcopy(
                    c["hand_eye_calibration"]
                )
                for k in (
                    "method",
                    "num_frames_used",
                    "recordings_used",
                    "held_out_reproj_px",
                    "mean_reproj_residual_px",
                ):
                    if k in c:
                        out["cameras"][name][k] = c[k]
                done.append(name)
        notes["wrist"] = done
    out["migration"] = {"tool": "raiden.calibration.migrate", "notes": notes}
    return stamp(out)  # the poses changed above are re-stamped


def snapshot_key(cal: dict) -> str:
    """sha256 (16 hex) of a recorded snapshot's poses, rounded to 1e-6: the same for every episode of a session"""
    parts = {}
    for n, c in sorted(cal.get("cameras", {}).items()):
        e = c.get("hand_eye_calibration") or c.get("extrinsics") or {}
        if "rotation_matrix" in e:
            parts[n] = np.round(
                np.r_[
                    np.ravel(e["rotation_matrix"]), np.ravel(e["translation_vector"])
                ],
                6,
            ).tolist()
    b = cal.get("bimanual_transform", {}).get("right_base_to_left_base")
    if b is not None:
        parts["bimanual"] = np.round(np.ravel(b), 6).tolist()
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:16]


def apply_registry(cal: dict, registry: dict) -> dict:
    """Corrected copy of a recorded snapshot from a station correction registry
    (``<station>_calibration_corrections.json``): the session's deltas for the static cameras and the bimanual
    transform (T_fixed = delta @ T_rec, runtime frame), the station's wrist hand-eyes and stereo offsets. A snapshot
    whose session is not in the registry gets only the frame conversion and the station-wide items."""
    key = snapshot_key(cal)
    out = to_runtime(cal)
    entry = registry.get("sessions", {}).get(key)
    if entry:
        for cam in ("ego_camera", "scene_camera"):
            T = camera_in_left(out, cam)
            if T is not None and cam in entry:
                _put(
                    out["cameras"][cam]["extrinsics"],
                    np.asarray(entry[cam]["delta"]) @ T,
                )
        T_rl = right_in_left(out)
        if T_rl is not None and "bimanual" in entry:
            T_rl = np.asarray(entry["bimanual"]["delta"]) @ T_rl
            out["bimanual_transform"]["right_base_to_left_base"] = np.linalg.inv(
                T_rl
            ).tolist()
            out["bimanual_transform"]["translation_m_right_base_in_left_base"] = T_rl[
                :3, 3
            ].tolist()
    st = registry.get("station_wide", {})
    for cam, w in st.get("wrist", {}).items():
        if w.get("hand_eye") and cam in out.get("cameras", {}):
            out["cameras"][cam]["hand_eye_calibration"] = {
                "success": True,
                **w["hand_eye"],
                "reference_frame": f"{cam.split('_')[0]}_grasp_site",
            }
            out["cameras"][cam]["method"] = w.get("method")
    for cam, sv in st.get("stereo", {}).items():
        if cam in out.get("cameras", {}):
            out["cameras"][cam]["stereo"] = sv
    out["migration"] = {
        "tool": "raiden.calibration.migrate.apply_registry",
        "registry_station": registry.get("station_name"),
        "snapshot_key": key,
        "session_found": bool(entry),
        "methods": {
            k: v.get("method") for k, v in (entry or {}).items() if isinstance(v, dict)
        },
    }
    return stamp(out)  # the poses changed above are re-stamped


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("paths", nargs="+", type=Path)
    ap.add_argument("--static", type=Path)
    ap.add_argument("--wrist", type=Path)
    ap.add_argument(
        "--registry",
        type=Path,
        help="station correction registry (overrides --static/--wrist)",
    )
    ap.add_argument("--moved-mm", type=float, default=30.0)
    ap.add_argument("--suffix", default="_v2")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    static_ref = json.loads(a.static.read_text()) if a.static else None
    wrist_ref = json.loads(a.wrist.read_text()) if a.wrist else None
    for p in a.paths:
        f = p / "calibration_results.json" if p.is_dir() else p
        out = (
            apply_registry(
                json.loads(f.read_text()), json.loads(a.registry.read_text())
            )
            if a.registry
            else migrate(json.loads(f.read_text()), static_ref, wrist_ref, a.moved_mm)
        )
        dst = f.with_name(f.stem + a.suffix + f.suffix)
        print(
            f"{f} -> {dst}: {json.dumps(out['migration'].get('notes', out['migration']))}"
        )
        if not a.dry_run:
            dst.write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
