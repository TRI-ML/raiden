"""The 30 Hz per-frame table of an episode, from the native robot log, camera times and calibration.

The robot log (``robot_data.npz``, ~100 Hz) is the source of truth; this module samples it on the
frame grid (the reference camera's capture times):

* measured joints, velocities, efforts and the leader arms: linear interpolation at grid time;
* commands: sample-and-hold (the last command at or before grid time, ``hold``, the default) or
  linear interpolation (``linear``);
* EE poses: FK at ``grasp_site`` of those joints, both arms in the world (= left arm base) frame;
* wrist extrinsics: T_world_from_base . FK(q + dq) . E with q interpolated at *that camera's own*
  capture time; fixed cameras: their calibrated pose, repeated;
* discrete per-sample flags (HG-DAgger's ``control_source``): the nearest sample
  (:func:`resample_flag_nearest`), never interpolated.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from raiden.dataset import geometry, spec

#: robot_data keys that make up the 14-wide measured / commanded vectors
_POS7 = ("follower_l_joint_pos_7d", "follower_r_joint_pos_7d")
_CMD7 = ("follower_l_joint_cmd", "follower_r_joint_cmd")
_VEL = (
    ("follower_l_joint_vel", "follower_l_gripper_vel"),
    ("follower_r_joint_vel", "follower_r_gripper_vel"),
)
_EFF = (
    ("follower_l_joint_eff", "follower_l_gripper_eff"),
    ("follower_r_joint_eff", "follower_r_gripper_eff"),
)
_LEADER = ("leader_l_joint_pos", "leader_r_joint_pos")


def _as2d(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a)
    return a[:, None] if a.ndim == 1 else a.reshape(len(a), -1)


def interp_linear(tq: np.ndarray, t: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Linear interpolation of rows of ``x`` (sampled at int64 ns ``t``) at ``tq``; clamps outside."""
    x = _as2d(x).astype(np.float64)
    t0 = int(t[0])
    tf = (np.asarray(t, dtype=np.int64) - t0).astype(np.float64)
    qf = (np.asarray(tq, dtype=np.int64) - t0).astype(np.float64)
    return np.stack([np.interp(qf, tf, x[:, d]) for d in range(x.shape[1])], axis=1)


def interp_hold(tq: np.ndarray, t: np.ndarray, x: np.ndarray) -> np.ndarray:
    """The last row of ``x`` at or before each ``tq`` (the first row before the log starts)."""
    x = _as2d(x).astype(np.float64)
    idx = np.searchsorted(np.asarray(t, dtype=np.int64), tq, side="right") - 1
    return x[np.clip(idx, 0, len(x) - 1)]


def resample_flag_nearest(
    flag_raw: np.ndarray, robot_ts: np.ndarray, ref_ts: np.ndarray
) -> np.ndarray:
    """A discrete per-robot-sample flag on the frame grid, by NEAREST timestamp (int8).

    ``control_source`` (0 = policy, 1 = human takeover) must never be interpolated: ``np.interp``
    would smear it into a fraction. Ties pick the earlier sample; frames outside the log clamp to
    its first / last sample.
    """
    flag_raw = np.asarray(flag_raw).reshape(-1)
    ridx = np.clip(np.searchsorted(robot_ts, ref_ts), 1, len(robot_ts) - 1)
    pick_left = np.abs(ref_ts - robot_ts[ridx - 1]) <= np.abs(ref_ts - robot_ts[ridx])
    ridx = np.clip(np.where(pick_left, ridx - 1, ridx), 0, len(flag_raw) - 1)
    return flag_raw[ridx].astype(np.int8)


def _vector14(robot, keys, tq, t, how) -> Optional[np.ndarray]:
    f = interp_hold if how == "hold" else interp_linear
    parts = []
    for k in keys:
        if isinstance(k, tuple):  # (6-joint key, 1-gripper key)
            if k[0] not in robot or k[1] not in robot:
                return None
            parts.append(f(tq, t, np.c_[_as2d(robot[k[0]]), _as2d(robot[k[1]])]))
        else:
            if k not in robot:
                return None
            parts.append(f(tq, t, robot[k]))
    return np.concatenate(parts, axis=1)


@dataclass
class FrameTable:
    columns: Dict[str, np.ndarray]
    extrinsics_source: Dict[str, dict] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)
    T_left_from_right: Optional[np.ndarray] = None

    @property
    def num_frames(self) -> int:
        return len(self.columns["frame_index"])


def build_frame_table(
    robot: Dict[str, np.ndarray],
    grid_ts: np.ndarray,
    cam_ts: Dict[str, np.ndarray],
    cameras: List[str],
    roles: Dict[str, str],
    calib: Optional[dict],
    command_interp: str = spec.DEFAULT_COMMAND_INTERP,
    control: str = "leader",
    rgb_ok: Optional[Dict[str, np.ndarray]] = None,
    static_fallback: Optional[Dict[str, np.ndarray]] = None,
    wrist_fallback: Optional[Dict[str, np.ndarray]] = None,
) -> FrameTable:
    """All per-frame columns as numpy arrays.

    ``calib`` must already be normalized (:func:`geometry.normalize_calibration`).
    ``static_fallback``: T_world_from_cam for fixed cameras the calibration does not cover
    (e.g. the poses a source format stored). ``wrist_fallback``: per-frame wrist poses to use when
    the calibration has no hand-eye for that camera (flagged as such).
    """
    if command_interp not in spec.COMMAND_INTERP:
        raise ValueError(f"command_interp must be one of {spec.COMMAND_INTERP}")
    grid_ts = np.asarray(grid_ts, dtype=np.int64)
    n = len(grid_ts)
    t = np.asarray(robot["timestamps"], dtype=np.int64)
    if len(t) < 2 or np.any(np.diff(t) <= 0):
        raise ValueError(
            "robot log timestamps must be strictly increasing (>= 2 samples)"
        )
    notes: List[str] = []
    cols: Dict[str, np.ndarray] = {
        "frame_index": np.arange(n, dtype=np.int32),
        "timestamp_ns": grid_ts,
    }
    for cam in cameras:
        cols[f"ts_ns.{cam}"] = np.asarray(cam_ts[cam], dtype=np.int64)
    skew = np.zeros(n)
    for cam in cameras:
        skew = np.maximum(skew, np.abs(cols[f"ts_ns.{cam}"] - grid_ts) / 1e6)
    cols["sync_skew_ms"] = skew.astype(np.float32)

    def need(v, what):
        if v is None:
            raise ValueError(f"robot log lacks the arrays for {what}")
        return v

    pos = need(_vector14(robot, _POS7, grid_ts, t, "linear"), "observation.joint_pos")
    cmd = need(_vector14(robot, _CMD7, grid_ts, t, command_interp), "action.joint_cmd")
    vel = _vector14(robot, _VEL, grid_ts, t, "linear")
    eff = _vector14(robot, _EFF, grid_ts, t, "linear")
    nan14 = np.full((n, 14), np.nan)
    if vel is None:
        notes.append("joint velocities not in the robot log: NaN")
    if eff is None:
        notes.append("joint efforts not in the robot log: NaN")
    leader = None
    if control == "leader" and all(k in robot for k in _LEADER):
        leader = np.concatenate(
            [interp_linear(grid_ts, t, robot[k])[:, :6] for k in _LEADER], axis=1
        )
    cols["observation.joint_pos"] = pos.astype(np.float32)
    cols["observation.joint_vel"] = (vel if vel is not None else nan14).astype(
        np.float32
    )
    cols["observation.joint_eff"] = (eff if eff is not None else nan14).astype(
        np.float32
    )
    cols["action.joint_cmd"] = cmd.astype(np.float32)
    cols["action.leader_joint_pos"] = (
        leader if leader is not None else np.full((n, 12), np.nan)
    ).astype(np.float32)

    T_lr = geometry.T_left_from_right(calib)
    if T_lr is None:
        notes.append(
            "no bimanual_transform in the calibration: right-arm poses stay in right_arm_base"
        )
    T_r = T_lr if T_lr is not None else np.eye(4)

    def ee(q14):
        L = geometry.pose12(geometry.fk(q14[:, 0:6]))
        R = geometry.pose12(T_r @ geometry.fk(q14[:, 7:13]))
        return np.concatenate([L, R], axis=1).astype(np.float32)

    cols["observation.ee_pose"] = ee(pos)
    cols["action.ee_pose"] = ee(cmd)
    cols["quality.robot_in_range"] = (grid_ts >= t[0]) & (grid_ts <= t[-1])
    n_out = int((~cols["quality.robot_in_range"]).sum())
    if n_out:
        notes.append(f"{n_out} frame(s) outside the robot log: joints clamped")

    ext_src: Dict[str, dict] = {}
    for cam in cameras:
        role = roles.get(cam, "scene")
        rotated = cam in geometry.FLIP_CAMERAS
        if role in geometry.WRIST_ROLES:
            joint_key = geometry.ROLE_TO_JOINT_KEY[role]
            he = geometry.hand_eye(calib, cam)
            if he is not None and joint_key in robot:
                E, dq = he
                q_cam = interp_linear(cols[f"ts_ns.{cam}"], t, robot[joint_key])
                T_wb = T_lr if role == "right_wrist" else None
                T = geometry.wrist_extrinsics(q_cam, E, dq, rotated, T_wb)
                ext_src[cam] = {
                    "kind": "wrist",
                    "source": "fk_hand_eye",
                    "arm": role.split("_")[0],
                    "joint_offsets": dq is not None,
                    "time": "camera_capture",
                }
            elif wrist_fallback is not None and cam in wrist_fallback:
                T = np.asarray(wrist_fallback[cam], dtype=np.float64).reshape(n, 4, 4)
                ext_src[cam] = {"kind": "wrist", "source": "as_provided"}
                notes.append(
                    f"{cam}: no hand-eye in the calibration; source poses kept"
                )
            else:
                T = np.full((n, 4, 4), np.nan)
                ext_src[cam] = {"kind": "wrist", "source": "unavailable"}
                notes.append(f"{cam}: no hand-eye calibration; extrinsics NaN")
        else:
            T0 = geometry.static_extrinsic(calib, cam)
            src = "calibration"
            if T0 is None and static_fallback is not None and cam in static_fallback:
                T0 = np.asarray(static_fallback[cam], dtype=np.float64).reshape(4, 4)
                src = "as_provided"
            if T0 is None:
                T = np.full((n, 4, 4), np.nan)
                src = "unavailable"
                notes.append(f"{cam}: no extrinsics in the calibration; NaN")
            else:
                T = np.tile(T0[None], (n, 1, 1))
            ext_src[cam] = {"kind": "static", "source": src}
        cols[f"extrinsics.{cam}"] = T.reshape(n, 16).astype(np.float32)
        ok = None if rgb_ok is None else rgb_ok.get(cam)
        cols[f"quality.rgb_ok.{cam}"] = (
            np.ones(n, dtype=bool) if ok is None else np.asarray(ok, dtype=bool)[:n]
        )
    return FrameTable(cols, ext_src, notes, T_lr)


def robot_to_arrow(robot: Dict[str, np.ndarray]):
    """The robot log verbatim: 1-D arrays as scalar columns, N-D as fixed-size lists (dtypes kept)."""
    import pyarrow as pa

    arrays, names = [], []
    order = ["timestamps"] + [k for k in robot if k != "timestamps"]
    for k in order:
        a = np.asarray(robot[k])
        if a.ndim == 1:
            arrays.append(pa.array(a))
        else:
            width = int(np.prod(a.shape[1:]))
            flat = pa.array(np.ascontiguousarray(a).reshape(-1))
            arrays.append(pa.FixedSizeListArray.from_arrays(flat, width))
        names.append(k)
    return pa.Table.from_arrays(arrays, names=names)


def table_to_numpy(table, name: str) -> np.ndarray:
    """A column back as (N,) or (N, D) numpy."""
    import pyarrow as pa

    col = table.column(name).combine_chunks()
    if pa.types.is_fixed_size_list(col.type):
        width = col.type.list_size
        values = col.flatten().to_numpy(zero_copy_only=False)
        return values.reshape(-1, width)
    if pa.types.is_list(col.type) or pa.types.is_large_list(col.type):
        return np.asarray(col.to_pylist())
    return col.to_numpy(zero_copy_only=False)


def robot_from_arrow(table) -> Dict[str, np.ndarray]:
    return {name: table_to_numpy(table, name) for name in table.column_names}
