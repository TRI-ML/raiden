"""Poses of a converted dataset: FK, calibration snapshots and camera extrinsics.

The kinematics are i2rt's YAM + linear-4310 at ``grasp_site``; the wrist-camera conventions are
the 180-degree mount of the right wrist camera and the role -> joint key map; the calibration
helpers put every snapshot into the frame Raiden's FK uses (``base_frame.to_runtime``) and give the
wrist pose as FK(q + dq) . E (``joint_offsets``).
"""

from __future__ import annotations

import copy
import hashlib
import json
import warnings
from typing import Dict, Optional, Tuple

import numpy as np

#: cameras mounted upside down: their images, K and poses get a 180-degree correction
FLIP_CAMERAS = {"right_wrist_camera"}

#: wrist camera role -> the robot_data.npz joint key its pose follows
ROLE_TO_JOINT_KEY: Dict[str, str] = {
    "left_wrist": "follower_l_joint_pos",
    "right_wrist": "follower_r_joint_pos",
}

#: 180-degree rotation about the optical (z) axis: E . R_FLIP_180 is the upside-down camera upright
R_FLIP_180 = np.array(
    [
        [-1.0, 0.0, 0.0, 0.0],
        [0.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float32,
)

WRIST_ROLES = ("left_wrist", "right_wrist")

_kinematics = None


def get_kinematics():
    """The YAM + linear-4310 MuJoCo FK at ``grasp_site`` (loaded once)."""
    global _kinematics
    if _kinematics is None:
        from i2rt.robots.kinematics import Kinematics

        from raiden._xml_paths import get_yam_4310_linear_xml_path

        _kinematics = Kinematics(get_yam_4310_linear_xml_path(), "grasp_site")
    return _kinematics


def fk(q: np.ndarray) -> np.ndarray:
    """(N, >=6) arm joints -> (N, 4, 4) float64 ``grasp_site`` poses in that arm's base frame."""
    kin = get_kinematics()
    nq = kin._configuration.model.nq
    q = np.atleast_2d(np.asarray(q, dtype=np.float64))
    out = np.empty((len(q), 4, 4), dtype=np.float64)
    full = np.zeros(nq, dtype=np.float64)
    for i, qi in enumerate(q):
        full[:] = 0.0
        full[:6] = qi[:6]
        out[i] = kin.fk(full)
    return out


def pose12(T: np.ndarray) -> np.ndarray:
    """(N, 4, 4) -> (N, 12) [xyz, rot9 row-major]."""
    return np.concatenate([T[:, :3, 3], T[:, :3, :3].reshape(-1, 9)], axis=1)


def from_pose12(p: np.ndarray) -> np.ndarray:
    p = np.atleast_2d(p)
    T = np.tile(np.eye(4), (len(p), 1, 1))
    T[:, :3, 3] = p[:, :3]
    T[:, :3, :3] = p[:, 3:12].reshape(-1, 3, 3)
    return T


def _T(rec: dict) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = np.asarray(rec["rotation_matrix"], dtype=np.float64)
    T[:3, 3] = np.asarray(rec["translation_vector"], dtype=np.float64).reshape(3)
    return T


# ── calibration ───────────────────────────────────────────────────────────────


def normalize_calibration(calib: Optional[dict]) -> Optional[dict]:
    """The snapshot in the RUNTIME base frame (idempotent); None stays None."""
    if not calib:
        return None
    from raiden.calibration.base_frame import to_runtime

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return to_runtime(copy.deepcopy(calib))


def calibration_id(calib: dict) -> str:
    """Content id of a (normalized) calibration snapshot: ``c_`` + 12 hex of its canonical JSON."""
    blob = json.dumps(calib, sort_keys=True, separators=(",", ":")).encode()
    return "c_" + hashlib.sha256(blob).hexdigest()[:12]


def T_left_from_right(calib: Optional[dict]) -> Optional[np.ndarray]:
    """Right arm base in the left arm base (= world), from a normalized snapshot."""
    if not calib:
        return None
    from raiden.calibration.base_frame import right_in_left

    return right_in_left(calib)


def camera_role(name: str, camera_config: Optional[dict] = None) -> str:
    """Role from the recording's camera config, else from the name (``left_wrist_camera`` ...)."""
    role = ((camera_config or {}).get(name) or {}).get("role")
    if role:
        return str(role)
    for r in WRIST_ROLES:
        if name.startswith(r):
            return r
    return "scene"


def static_extrinsic(calib: Optional[dict], name: str) -> Optional[np.ndarray]:
    """T_world_from_cam of a fixed camera from a normalized snapshot, or None."""
    cam = ((calib or {}).get("cameras") or {}).get(name) or {}
    if "hand_eye_calibration" in cam:
        return None
    ext = cam.get("extrinsics") or {}
    if ext.get("success") and "rotation_matrix" in ext and "translation_vector" in ext:
        return _T(ext)
    return None


def hand_eye(
    calib: Optional[dict], name: str
) -> Optional[Tuple[np.ndarray, Optional[np.ndarray]]]:
    """(E = camera in <arm>_grasp_site, dq or None) of a wrist camera, or None."""
    cam = ((calib or {}).get("cameras") or {}).get(name) or {}
    he = cam.get("hand_eye_calibration")
    if not he or not he.get("success") or "rotation_matrix" not in he:
        return None
    from raiden.calibration.joint_offsets import hand_eye_joint_offsets

    return _T(he), hand_eye_joint_offsets(he, name)


def wrist_extrinsics(
    q_arm: np.ndarray,
    E: np.ndarray,
    dq: Optional[np.ndarray],
    rotated_180: bool,
    T_world_from_base: Optional[np.ndarray],
) -> np.ndarray:
    """Per-frame T_world_from_cam of a wrist camera: T_wb . FK(q + dq) . E [. R_180]."""
    from raiden.calibration.joint_offsets import offset_joints

    q = offset_joints(np.asarray(q_arm, dtype=np.float64)[:, :6], dq)
    E = np.asarray(E, dtype=np.float64)
    if rotated_180:
        E = E @ R_FLIP_180.astype(np.float64)
    T = fk(q) @ E
    if T_world_from_base is not None:
        T = np.asarray(T_world_from_base, dtype=np.float64) @ T
    return T


def is_identity(T: np.ndarray, atol: float = 1e-6) -> np.ndarray:
    """(N, 4, 4) or (N, 16) -> (N,) bool."""
    T = np.asarray(T, dtype=np.float64).reshape(-1, 16)
    return np.all(np.abs(T - np.eye(4).reshape(16)) < atol, axis=1)


def rotation_error(T: np.ndarray) -> np.ndarray:
    """max |R^T R - I| per pose, and |det R - 1| folded in: (N,)."""
    T = np.asarray(T, dtype=np.float64).reshape(-1, 4, 4)
    R = T[:, :3, :3]
    orth = np.abs(np.einsum("nji,njk->nik", R, R) - np.eye(3)).max(axis=(1, 2))
    det = np.abs(np.linalg.det(R) - 1.0)
    return np.maximum(orth, det)


def roles_to_joint_key(roles: Dict[str, str]) -> Dict[str, str]:
    return {
        cam: ROLE_TO_JOINT_KEY[role]
        for cam, role in roles.items()
        if role in ROLE_TO_JOINT_KEY
    }


__all__ = [
    "FLIP_CAMERAS",
    "R_FLIP_180",
    "ROLE_TO_JOINT_KEY",
    "calibration_id",
    "camera_role",
    "fk",
    "get_kinematics",
    "from_pose12",
    "hand_eye",
    "is_identity",
    "normalize_calibration",
    "pose12",
    "rotation_error",
    "static_extrinsic",
    "T_left_from_right",
    "wrist_extrinsics",
]
