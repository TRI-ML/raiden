"""Fidex fiducial-board calibration — solve library + non-interactive flow.

Single consolidated module (2026-07): the load-bearing pieces of the former
exo_auto.py, exo_calibrate_fidex.py (camera helpers), and
wrist_calibrate_bimanual_onestage_fidex.py (wrist hand-eye helpers), plus the
capture-replay flow from fidex_capture_replay.py. See README history in git.

Contents:
  1. Pooled-PnP solve library (the boards themselves: raiden.calibration.boards)
  2. ZED camera helpers (native open, grab, HD720 intrinsics read)
  3. Wrist hand-eye helpers (FK, marker partition, record schema)
  4. run_fidex_capture_replay(): move -> capture -> home -> solve offline

Safety invariant (hard-won): NOTHING GIL-heavy (detect/PnP/render) runs while
a motor chain is live. Cameras only grab raw frames during motion; all
solving happens after the arms are home and torque is released.
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from raiden.calibration.boards import (
    ARUCO_DICT,
    BOARD_IDS,
    LEFT_BOARD,
    RIGHT_BOARD,
    do_est_aruco_pose,
    link_to_aruco_transform,
    load_bimanual_configs,
)


# ═══════════════════════════════════════════════════════════════════════════
# 1. Solve library (from exo_auto.py)
# ═══════════════════════════════════════════════════════════════════════════

# ----------------------------------------------------------------------
# _solve_multiframe_pose — inlined verbatim from exo_calibrate_fidex.py so
# this module is self-contained.
# ----------------------------------------------------------------------


def _solve_multiframe_pose(
    obj_pts: np.ndarray,
    img_pts: np.ndarray,
    K: np.ndarray,
    dist: np.ndarray,
    board_length: float,
):
    """Same post-processing as ``do_est_aruco_pose`` (ambiguity resolution,
    center-offset shift, Y/Z column flip), but applied to a pre-pooled
    correspondence set across multiple frames.

    Returns (T_aruco_in_cam_4x4, residual_px) or (None, None) on failure.
    """
    ok, rvecs, tvecs, _ = cv2.solvePnPGeneric(
        obj_pts.astype(np.float32),
        img_pts.astype(np.float32),
        K,
        dist,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not ok or not rvecs:
        return None, None

    # Ambiguity disambiguation — same heuristic as do_est_aruco_pose.
    best_idx = 0
    for i, (rv, tv) in enumerate(zip(rvecs, tvecs)):
        R_mat, _ = cv2.Rodrigues(rv)
        normal = R_mat @ np.array([0.0, 0.0, 1.0])
        if tv[2] > 0 and normal[2] < 0:
            best_idx = i
            break
    rvec = rvecs[best_idx][:, 0]
    tvec = tvecs[best_idx][:, 0]

    R_mat = cv2.Rodrigues(rvec)[0]
    center_offset_board = np.array(
        [board_length / 2, board_length / 2, 0], dtype=np.float64
    )
    tvec_shifted = tvec + R_mat.dot(center_offset_board)

    est = np.eye(4)
    est[:3, 3] = tvec_shifted
    est[:3, :3] = R_mat
    est[:, 1:-1] *= -1  # same Y/Z column flip do_est_aruco_pose applies

    proj, _ = cv2.projectPoints(obj_pts.astype(np.float32), rvec, tvec, K, dist)
    residual = float(
        np.linalg.norm(proj.reshape(-1, 2) - img_pts.reshape(-1, 2), axis=1).mean()
    )
    return est, residual


# ----------------------------------------------------------------------
# Pooling
# ----------------------------------------------------------------------


class BoardPoseHistory:
    """Ring buffer of `(obj_pts, img_pts, residual_px)` for one arm on one cam.

    top_k_concatenated returns the union of the K lowest-residual entries
    for a single pooled PnP solve.
    """

    def __init__(self, max_size: int = 30):
        self.max_size = int(max_size)
        self.entries: list[tuple[np.ndarray, np.ndarray, float]] = []

    def add(self, obj_pts: np.ndarray, img_pts: np.ndarray, residual_px: float) -> None:
        self.entries.append((obj_pts, img_pts, float(residual_px)))
        if len(self.entries) > self.max_size:
            # drop the WORST entry, not the oldest — high-res frames are more
            # valuable than recency
            worst = max(range(len(self.entries)), key=lambda i: self.entries[i][2])
            self.entries.pop(worst)

    def top_k_concatenated(self, k: int = 10):
        if not self.entries:
            return None, None, 0, float("nan")
        top = sorted(self.entries, key=lambda e: e[2])[:k]
        obj_cat = np.concatenate([e[0] for e in top], axis=0)
        img_cat = np.concatenate([e[1] for e in top], axis=0)
        return obj_cat, img_cat, len(top), float(np.mean([e[2] for e in top]))


# ----------------------------------------------------------------------
# Detection + per-frame per-arm solve
# ----------------------------------------------------------------------

_ARM1_IDS = frozenset(BOARD_IDS[RIGHT_BOARD])  # the right arm's board, 217-225
_ARM2_IDS = frozenset(BOARD_IDS[LEFT_BOARD])  # the left arm's board, 226-234


def detect_and_split_boards(bgr: np.ndarray):
    """One `cv2.aruco.detectMarkers` call, split by ID range.

    Returns `(arm1_corners_est, arm2_corners_est)`; each is either None
    or a `(corners_subset, ids_subset, [])` tuple ready to pass into
    `do_est_aruco_pose(..., corners_est=...)`.
    """
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    corners_all, ids_all, _ = cv2.aruco.detectMarkers(
        gray, ARUCO_DICT, parameters=cv2.aruco.DetectorParameters()
    )
    if ids_all is None:
        return None, None
    ids_flat = ids_all.flatten()

    def _sub(id_set):
        mask = np.array([int(i) in id_set for i in ids_flat])
        if not mask.any():
            return None
        return (
            [corners_all[i] for i in np.where(mask)[0]],
            ids_all[mask].reshape(-1, 1),
            [],
        )

    return _sub(_ARM1_IDS), _sub(_ARM2_IDS)


def solve_arm_frame(
    bgr: np.ndarray,
    corners_est,
    aruco_board,
    board_length: float,
    T_aruco_to_link: np.ndarray,
    K: np.ndarray,
    dist: np.ndarray,
    history: BoardPoseHistory,
    top_k: int = 10,
) -> Optional[dict]:
    """Per-frame per-arm: single-shot PnP, add to history, pooled solve.

    Returns dict with keys `T_cam_in_arm_base` (4,4), `multi_resid_px`,
    `n_used` — or None if no detection this frame.
    """
    if corners_est is None:
        return None
    try:
        result = do_est_aruco_pose(
            bgr,
            ARUCO_DICT,
            aruco_board,
            board_length,
            cameraMatrix=K,
            distCoeffs=dist,
            corners_est=corners_est,
        )
    except Exception:
        return None
    if result == -1:
        return None

    T_aruco_in_cam_single = result["est_aruco_pose"]

    # Undo do_est_aruco_pose's board-center shift so the (obj, img) pairs
    # we cache use the standard corner-origin convention.
    rvec, tvec_shifted = result["rtvec"]
    R = cv2.Rodrigues(rvec)[0]
    center_offset = np.array([board_length / 2, board_length / 2, 0])
    tvec_corner = tvec_shifted - R @ center_offset
    obj_cam, img_pts = result["obj_img_pts"]
    obj_board = (R.T @ (obj_cam.T - tvec_corner.reshape(3, 1))).T
    proj_chk, _ = cv2.projectPoints(
        obj_board.astype(np.float32),
        rvec,
        tvec_corner,
        np.asarray(result["cameraMatrix"], np.float64),
        (
            np.asarray(result["distCoeffs"], np.float64).reshape(-1)
            if result.get("distCoeffs") is not None
            else dist
        ),
    )
    residual = float(
        np.linalg.norm(proj_chk.reshape(-1, 2) - img_pts.reshape(-1, 2), axis=1).mean()
    )

    history.add(obj_board, img_pts, residual)

    # Pooled solve using the K lowest-residual entries so far.
    obj_pool, img_pool, n_used, _ = history.top_k_concatenated(k=top_k)
    T_aruco_in_cam = T_aruco_in_cam_single
    multi_resid = float("nan")
    if obj_pool is not None and len(obj_pool) >= 4:
        mf, mf_resid = _solve_multiframe_pose(obj_pool, img_pool, K, dist, board_length)
        if mf is not None:
            T_aruco_in_cam = mf
            multi_resid = mf_resid

    T_link_in_cam = T_aruco_in_cam @ T_aruco_to_link
    return {
        "T_cam_in_arm_base": np.linalg.inv(T_link_in_cam),
        "multi_resid_px": multi_resid,
        "n_used": n_used,
    }


def _board_raw_to_aruco(board_length: float) -> np.ndarray:
    """Fixed transform from a board's RAW PnP frame (corner-origin, OpenCV
    convention — the frame the pooled ``obj_board`` points live in) to the
    exo 'aruco' frame that ``link_to_aruco_transform`` expects. Encodes the
    center shift + Y/Z column flip that ``_solve_multiframe_pose`` applies:
    ``T_aruco_in_cam = T_raw_in_cam @ M`` with M = (diag(1,-1,-1), center).
    """
    M = np.eye(4)
    M[:3, :3] = np.diag([1.0, -1.0, -1.0])
    M[:3, 3] = [board_length / 2.0, board_length / 2.0, 0.0]
    return M


def fuse_camera_pose(
    hist_arm1: BoardPoseHistory,
    hist_arm2: BoardPoseHistory,
    T_right_in_left: np.ndarray,
    L1: np.ndarray,  # link_to_aruco_transform(arm1 board cfg)
    L2: np.ndarray,  # link_to_aruco_transform(arm2 board cfg)
    blen1: float,
    blen2: float,
    K: np.ndarray,
    dist: np.ndarray,
    top_k: int = 10,
    T_init_cam_in_left: Optional[np.ndarray] = None,
) -> Optional[dict]:
    """Solve ONE camera pose from BOTH boards' pooled correspondences.

    The per-board solves each use only 9 markers and inherit that board's
    geometry bias entirely (measured on russet: ego's two per-board poses
    disagree by ~22mm/2deg while each is sub-pixel). Fusing all 18 markers
    into a single PnP in the LEFT-BASE frame splits the bias and roughly
    sqrt(2)s the noise.

    Board points map to left base as ``W_k @ L_k @ inv(M_k)`` (W1 = the
    calibrated right-base-in-left, W2 = identity; M = raw->aruco shim).
    Returns {"T_cam_in_left_base", "resid_px", "n_used"} or None.
    """
    obj_all, img_all, n_used = [], [], 0
    for hist, W, L, blen in (
        (hist_arm1, np.asarray(T_right_in_left), L1, blen1),
        (hist_arm2, np.eye(4), L2, blen2),
    ):
        obj, img, n, _ = hist.top_k_concatenated(k=top_k)
        if obj is None or len(obj) < 4:
            continue
        T_raw_in_left = W @ L @ np.linalg.inv(_board_raw_to_aruco(blen))
        obj_left = (T_raw_in_left[:3, :3] @ obj.T + T_raw_in_left[:3, 3:4]).T
        obj_all.append(obj_left)
        img_all.append(img)
        n_used += n
    if len(obj_all) < 2:
        return None  # need BOTH boards for a fused solve
    obj_cat = np.concatenate(obj_all).astype(np.float32)
    img_cat = np.concatenate(img_all).astype(np.float32)
    # Both boards lie in (nearly) the same table plane, so the fused point
    # set is planar — planar PnP has a two-fold mirror ambiguity, and an
    # unseeded ITERATIVE solve can converge to the wrong branch for oblique
    # views (observed: scene camera pose mirrored to x=-0.60). Seed with the
    # initial-guess pose when provided so refinement stays on the physical
    # branch.
    if T_init_cam_in_left is not None:
        T_lc = np.linalg.inv(np.asarray(T_init_cam_in_left))
        rvec0 = cv2.Rodrigues(T_lc[:3, :3])[0]
        tvec0 = T_lc[:3, 3].reshape(3, 1).copy()
        ok, rvec, tvec = cv2.solvePnP(
            obj_cat,
            img_cat,
            K,
            dist,
            rvec=rvec0,
            tvec=tvec0,
            useExtrinsicGuess=True,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
    else:
        ok, rvec, tvec = cv2.solvePnP(
            obj_cat, img_cat, K, dist, flags=cv2.SOLVEPNP_ITERATIVE
        )
    if not ok:
        return None
    proj, _ = cv2.projectPoints(obj_cat, rvec, tvec, K, dist)
    resid = float(
        np.linalg.norm(proj.reshape(-1, 2) - img_cat.reshape(-1, 2), axis=1).mean()
    )
    T_left_in_cam = np.eye(4)
    T_left_in_cam[:3, :3] = cv2.Rodrigues(rvec)[0]
    T_left_in_cam[:3, 3] = tvec.reshape(3)
    return {
        "T_cam_in_left_base": np.linalg.inv(T_left_in_cam),
        "resid_px": resid,
        "n_used": int(n_used),
    }


def solve_scene_extrinsics(
    cam_states: Dict[str, dict],
    b1,
    b2,
    l1,
    l2,
    top_k: int = 10,
) -> Tuple[Dict[str, dict], Optional[np.ndarray]]:
    """Shared solve stage for autocal + capture-replay.

    ``cam_states``: name -> {"h1", "h2" (BoardPoseHistory), "K", "dist"}.

    1. Per-board solves for every camera.
    2. Bimanual transform (right base in left base) from the camera with the
       BEST combined residual that saw both boards (not dict-order luck).
    3. FUSED camera pose per camera from both boards' correspondences (18
       markers) — stored as the camera extrinsic; falls back to the arm2
       per-board solve when a camera only saw one board.

    Returns (result dict in the save_bimanual_calibration_json shape,
    T_right_in_left or None).
    """
    L1 = link_to_aruco_transform(l1)
    L2 = link_to_aruco_transform(l2)
    T1i, T2i = np.linalg.inv(L1), np.linalg.inv(L2)

    per: Dict[str, tuple] = {}
    for name, c in cam_states.items():
        r1 = _final_solve(c["h1"], b1, l1.board_length, T1i, c["K"], c["dist"], top_k)
        r2 = _final_solve(c["h2"], b2, l2.board_length, T2i, c["K"], c["dist"], top_k)
        per[name] = (r1, r2)

    # Bimanual transform from the most self-consistent dual-board camera.
    T_rb = None
    best = None
    for name, (r1, r2) in per.items():
        if r1 is None or r2 is None:
            continue
        score = r1["multi_resid_px"] + r2["multi_resid_px"]
        if best is None or score < best[0]:
            best = (
                score,
                name,
                r2["T_cam_in_arm_base"] @ np.linalg.inv(r1["T_cam_in_arm_base"]),
            )
    if best is not None:
        T_rb = best[2]
        print(
            f"  [fidex] bimanual transform from {best[1]} "
            f"(combined resid {best[0]:.2f}px)"
        )

    result: Dict[str, dict] = {}
    for name, (r1, r2) in per.items():
        if r1 is None and r2 is None:
            continue
        pose = r2["T_cam_in_arm_base"] if r2 else None
        fused_resid = float("nan")
        if T_rb is not None and r1 is not None and r2 is not None:
            fu = fuse_camera_pose(
                cam_states[name]["h1"],
                cam_states[name]["h2"],
                T_rb,
                L1,
                L2,
                l1.board_length,
                l2.board_length,
                cam_states[name]["K"],
                cam_states[name]["dist"],
                top_k,
                T_init_cam_in_left=pose,
            )
            if fu is not None:
                d_seed = float(
                    np.linalg.norm(fu["T_cam_in_left_base"][:3, 3] - pose[:3, 3])
                )
                if d_seed < 0.10:
                    pose = fu["T_cam_in_left_base"]
                    fused_resid = fu["resid_px"]
                    print(
                        f"  [fidex] {name}: fused both-board pose, "
                        f"resid {fused_resid:.2f}px over "
                        f"{fu['n_used']} frames"
                    )
                else:
                    # Planar-PnP mirror branch or diverged refinement —
                    # keep the per-board pose rather than a wrong fusion.
                    print(
                        f"  [fidex] {name}: fused pose {d_seed * 100:.0f}cm "
                        f"from per-board seed — REJECTED, using arm2 pose"
                    )
        result[name] = {
            "T_cam_in_arm1_base": r1["T_cam_in_arm_base"] if r1 else None,
            "T_cam_in_arm2_base": pose,
            "multi_resid_arm1_px": r1["multi_resid_px"] if r1 else float("nan"),
            "multi_resid_arm2_px": r2["multi_resid_px"] if r2 else float("nan"),
            "fused_resid_px": fused_resid,
            "n_used_arm1": r1["n_used"] if r1 else 0,
            "n_used_arm2": r2["n_used"] if r2 else 0,
        }
    return result, T_rb


def _final_solve(
    history: BoardPoseHistory,
    aruco_board,
    board_length,
    T_aruco_to_link,
    K,
    dist,
    top_k,
):
    obj_pool, img_pool, n_used, _ = history.top_k_concatenated(k=top_k)
    if obj_pool is None or len(obj_pool) < 4:
        return None
    T_aruco_in_cam, resid = _solve_multiframe_pose(
        obj_pool, img_pool, K, dist, board_length
    )
    if T_aruco_in_cam is None:
        return None
    T_link_in_cam = T_aruco_in_cam @ T_aruco_to_link
    return {
        "T_cam_in_arm_base": np.linalg.inv(T_link_in_cam),
        "multi_resid_px": float(resid),
        "n_used": int(n_used),
    }


# ----------------------------------------------------------------------
# 5. Save (same schema as _save_bimanual_calibration)
# ----------------------------------------------------------------------

_RES_PX = {"HD720": [1280, 720], "HD1080": [1920, 1080], "HD2K": [2208, 1242]}


def save_bimanual_calibration_json(
    result: dict,
    cam_handles: list[dict],
    resolution: str,
    out_path: Path,
    T_right_in_left: Optional[np.ndarray] = None,
    single_arm: bool = False,
) -> None:
    """Write scene/ego records in the SAME schema the ChArUco runner emits —
    one plain ``cameras.<name>`` entry per camera (pose in ``left_arm_base``,
    ``rotation_matrix``/``translation_vector`` form) plus the top-level
    ``bimanual_transform``. No fidex-specific keys: the two calibrate methods
    produce interchangeable calibration_results.json files.

    Intrinsics: stores the handle's ``K_viz``/``viz_size`` (the ZED's native
    HD720 calibration) when present — teleop streams at HD720 and its focal
    is NOT a linear rescale of the HD1080 solve-time K. Falls back to the
    solve K at the solve resolution otherwise.

    Merges into an existing file (wrist hand-eye records are preserved).
    The per-arm solves still drive the bimanual transform; arm-1 references
    are recoverable as ``bimanual_transform.right_base_to_left_base @
    T_cam_in_left`` (see run_align).
    """
    from raiden.calibration.base_frame import (
        LEGACY_TO_RUNTIME,
        RUNTIME,
        RUNTIME_TO_LEGACY,
        stamp,
        to_runtime,
    )

    out_path = Path(out_path)
    # Poses are written in the frame Raiden's FK uses (base origin at the
    # housing bottom); an older file being merged into is converted first so
    # its wrist records stay consistent (raiden/calibration/base_frame.py).
    cal = to_runtime(json.loads(out_path.read_text())) if out_path.exists() else {}
    cal["base_frame"] = RUNTIME
    cams = cal.setdefault("cameras", {})
    img_size_solve = _RES_PX.get(resolution, [1920, 1080])

    h_by_name = {h["name"]: h for h in cam_handles}
    T1_ref = T2_ref = None
    for name, r in result.items():
        h = h_by_name[name]
        T_left = r["T_cam_in_arm2_base"]  # left base == world convention
        if T_left is not None:
            # the board solve is in the calibration model's base frame (10 mm up)
            T_left = LEGACY_TO_RUNTIME @ np.asarray(T_left)
            K = h.get("K_viz") if h.get("K_viz") is not None else h["K"]
            size = h.get("viz_size") or img_size_solve
            keep = {  # e.g. the stereo disparity offset: measured once, not by this solve
                k: v
                for k, v in cams.get(name, {}).items()
                if k not in ("intrinsics", "extrinsics")
            }
            cams[name] = {
                **keep,
                "intrinsics": {
                    "camera_matrix": np.asarray(K).tolist(),
                    "distortion_coeffs": np.asarray(h["dist"]).reshape(-1).tolist(),
                    "image_size": list(size),
                    "source": "zed_sdk_factory_calibration",
                },
                "extrinsics": {
                    "success": True,
                    "rotation_matrix": T_left[:3, :3].tolist(),
                    "translation_vector": T_left[:3, 3].tolist(),
                    "reference_frame": "left_arm_base",
                },
            }
        if T1_ref is None and r["T_cam_in_arm1_base"] is not None:
            T1_ref = r["T_cam_in_arm1_base"]
        if T2_ref is None and r["T_cam_in_arm2_base"] is not None:
            T2_ref = r["T_cam_in_arm2_base"]

    if single_arm:
        # Left arm only: there is no right base, so a transform kept from an
        # earlier bimanual calibration would describe an arm that isn't there.
        if cal.pop("bimanual_transform", None) is not None:
            print("  - single arm: dropped the stale bimanual_transform")
    elif T_right_in_left is not None:
        # Preferred: the transform chosen by solve_scene_extrinsics (best
        # dual-board camera), which the fused poses are consistent with.
        T_rb = LEGACY_TO_RUNTIME @ np.asarray(T_right_in_left) @ RUNTIME_TO_LEGACY
        cal["bimanual_transform"] = {
            "right_base_to_left_base": np.linalg.inv(T_rb).tolist(),
            "method": "fidex board solve",
            "translation_m_right_base_in_left_base": T_rb[:3, 3].tolist(),
        }
    elif T1_ref is not None and T2_ref is not None:
        # Fallback (legacy first-camera derivation).
        T_rb = LEGACY_TO_RUNTIME @ (T2_ref @ np.linalg.inv(T1_ref)) @ RUNTIME_TO_LEGACY
        cal["bimanual_transform"] = {
            "right_base_to_left_base": np.linalg.inv(T_rb).tolist(),
            "method": "fidex board solve",
            "translation_m_right_base_in_left_base": T_rb[:3, 3].tolist(),
        }

    stamp(
        cal
    )  # per-record frame stamps: code that predates them can't relabel what it writes
    out_path.write_text(json.dumps(cal, indent=2))
    print(
        f"  [fidex] wrote {out_path} — "
        f"{len(result)} cam(s), bimanual_transform="
        f"{'yes' if 'bimanual_transform' in cal else 'no'}"
    )


# ═══════════════════════════════════════════════════════════════════════════
# 2. ZED camera helpers (from exo_calibrate_fidex.py)
# ═══════════════════════════════════════════════════════════════════════════


def _scene_serial_from_config(camera_config_file: str, scene_cam_name: str) -> int:
    with open(camera_config_file) as f:
        cfg = json.load(f)
    if scene_cam_name not in cfg:
        raise RuntimeError(
            f"Camera {scene_cam_name!r} not in {camera_config_file}. "
            f"Available: {list(cfg)}"
        )
    return int(cfg[scene_cam_name]["serial"])


def _camera_from_config(camera_config_file: str, cam_name: str) -> Tuple[str, str]:
    """``(type, serial)`` of a camera in camera.json; type is ``"zed"`` (the default) or ``"realsense"``."""
    with open(camera_config_file) as f:
        cfg = json.load(f)
    if cam_name not in cfg:
        raise RuntimeError(
            f"Camera {cam_name!r} not in {camera_config_file}. Available: {list(cfg)}"
        )
    entry = cfg[cam_name]
    return str(entry.get("type", "zed")), str(entry["serial"])


# RealSense colour size for the board solve: the D405's largest colour mode. Teleop streams RealSenseCamera's
# default (640x480), whose intrinsics are read separately for the viz consumers.
_RS_SOLVE_SIZE = (1280, 720)


def _open_realsense_native(serial: str, size: Tuple[int, int] = _RS_SOLVE_SIZE):
    """Open a RealSense at ``size`` via raiden's RealSenseCamera. Returns (cam, K, dist, W, H), K/dist from the
    on-device calibration (Brown-Conrady, OpenCV order) of the colour stream at that size."""
    from raiden.cameras.realsense import RealSenseCamera

    cam = RealSenseCamera(f"realsense_{serial}", serial, fps=30)
    # Instance override of the 640x480 class defaults. Depth matches colour: on the D405 both come from the one
    # stereo sensor, which runs a single resolution ("Couldn't resolve requests" otherwise).
    cam._COLOR_W, cam._COLOR_H = size
    cam._DEPTH_W, cam._DEPTH_H = size
    cam.open()
    # Wait for the first frame: right after a reopen the pipeline runs before the sensor streams, and a burst
    # grabbed then comes back empty.
    t_end = time.time() + 5.0
    while not cam.grab():
        if time.time() > t_end:
            cam.close()
            raise RuntimeError(
                f"RealSense {serial}: no frames within 5 s of opening at {size}"
            )
    K, dist, (W, H) = cam.get_intrinsics()
    print(
        f"  ✓ Opened RealSense serial={serial} at {W}x{H}, K diag=({K[0, 0]:.1f},{K[1, 1]:.1f})"
    )
    return cam, K, dist, W, H


def _read_realsense_viz_K(serial: str):
    """``(K, [W, H], dist)`` of the colour stream teleop uses (RealSenseCamera's default size), or None."""
    from raiden.cameras.realsense import RealSenseCamera

    cam = RealSenseCamera(f"realsense_{serial}", serial, fps=30)
    try:
        cam.open()
        K, dist, (W, H) = cam.get_intrinsics()
        return K, [W, H], dist
    except Exception as e:
        print(f"  ⚠ RealSense {serial}: could not read the stream intrinsics ({e})")
        return None
    finally:
        cam.close()


def _undistort_captures(
    cams: Dict[str, dict],
    scene_frames: Dict[str, List[np.ndarray]],
    wrist_caps: Dict[str, List[Tuple[np.ndarray, List[np.ndarray]]]],
) -> None:
    """Undistort, in place, every captured frame of a camera with lens distortion, to that camera's own K.

    The ZED's images come rectified (zero distortion); a RealSense's don't. The multi-pose wrist solver projects
    with a pinhole K and no distortion, so the frames are undistorted once here and the camera's ``dist`` set to
    zero: every solve then sees the same pinhole camera. The original coefficients are kept as ``dist_raw``."""
    arm_of = {"wrist_r": "right", "wrist_l": "left"}
    for role, h in cams.items():
        dist = np.asarray(h["dist"], dtype=np.float64).reshape(-1)
        if not np.any(dist):
            continue
        und = lambda f: cv2.undistort(f, h["K"], dist)  # noqa: E731
        if role in scene_frames:
            scene_frames[role] = [und(f) for f in scene_frames[role]]
        arm = arm_of.get(role)
        if arm in wrist_caps:
            wrist_caps[arm] = [(q, [und(f) for f in fr]) for q, fr in wrist_caps[arm]]
        h["dist_raw"], h["dist"] = dist, np.zeros(5)
        print(f"  - {h['name']}: frames undistorted for the solve (k1={dist[0]:+.3f})")


def _open_backend_camera(name: str, cam_type: str, serial: str, fps: int = 30):
    """Open a camera the hardware backend provides (``make_camera``) through the
    Camera interface; returns (cam, K, dist, W, H) once it delivers a frame."""
    from raiden.hardware import active

    cam = active().make_camera(name=name, camera_type=cam_type, serial=serial, fps=fps)
    cam.open()
    t_end = time.time() + 5.0
    while not cam.grab():
        if time.time() > t_end:
            cam.close()
            raise RuntimeError(f"{name}: no frames within 5 s of opening")
    K, dist, (W, H) = cam.get_intrinsics()
    return (
        cam,
        np.asarray(K, dtype=np.float64),
        np.asarray(dist, dtype=np.float64).reshape(-1),
        int(W),
        int(H),
    )


def _open_zed_native(serial: int, resolution: str):
    """Open the ZED at the chosen resolution via pyzed (NOT raiden's ZedCamera,
    which is hardcoded to HD720). Returns (cam, K, dist, W, H)."""
    import pyzed.sl as sl

    res_map = {
        "HD720": sl.RESOLUTION.HD720,
        "HD1080": sl.RESOLUTION.HD1080,
        "HD2K": sl.RESOLUTION.HD2K,
    }
    if resolution not in res_map:
        raise ValueError(
            f"resolution must be one of {list(res_map)}, got {resolution!r}"
        )

    cam = sl.Camera()
    init = sl.InitParameters()
    init.set_from_serial_number(serial)
    init.camera_resolution = res_map[resolution]
    # HD1080+HD2K only support 15 fps max with depth NONE; HD720 supports 30.
    init.camera_fps = 30 if resolution == "HD720" else 15
    init.depth_mode = sl.DEPTH_MODE.NONE
    init.coordinate_units = sl.UNIT.METER

    status = cam.open(init)
    if status != sl.ERROR_CODE.SUCCESS:
        raise RuntimeError(
            f"Failed to open ZED (serial {serial}, {resolution}): {status}"
        )

    info = cam.get_camera_information()
    cal = info.camera_configuration.calibration_parameters.left_cam
    W = info.camera_configuration.resolution.width
    H = info.camera_configuration.resolution.height
    K = np.array(
        [[cal.fx, 0, cal.cx], [0, cal.fy, cal.cy], [0, 0, 1]], dtype=np.float64
    )
    dist = np.array(
        [cal.disto[0], cal.disto[1], cal.disto[2], cal.disto[3], cal.disto[4]],
        dtype=np.float64,
    )
    print(
        f"  ✓ Opened ZED serial={serial} at {resolution} → {W}x{H}, "
        f"K diag=({cal.fx:.1f},{cal.fy:.1f})"
    )
    return cam, K, dist, W, H


def _grab_bgr(cam) -> Optional[np.ndarray]:
    if hasattr(cam, "get_frame"):  # raiden RealSenseCamera
        if not cam.grab():
            return None
        return np.array(cam.get_frame().color)  # copy: the SDK reuses its buffer
    import pyzed.sl as sl

    image = sl.Mat()
    rt = sl.RuntimeParameters()
    if cam.grab(rt) != sl.ERROR_CODE.SUCCESS:
        return None
    cam.retrieve_image(image, sl.VIEW.LEFT)
    return cv2.cvtColor(image.get_data(), cv2.COLOR_BGRA2BGR)


# ═══════════════════════════════════════════════════════════════════════════
# 3. Wrist hand-eye helpers (from wrist_calibrate_bimanual_onestage_fidex.py)
# ═══════════════════════════════════════════════════════════════════════════


class _PoseHistory:
    """Sliding-window queue of per-frame (obj_pts, img_pts) ArUco correspondences
    + per-frame quality, used to compute a multi-frame robust pose.

    Adding statistically independent observations of the SAME (static) board
    from the SAME (static) camera tightens the pose far more than any
    rotation-averaging or pixel-median scheme: just pool all the
    correspondences and solve once.

    Quality score: (n_markers descending, then residual ascending). We keep
    a sliding ``max_size`` window and concatenate the top-K when asked.

    Motion guard: if a fresh single-frame translation jumps > reset_mm vs.
    the median of the recent queue, blow the queue away — board/camera moved
    and the older correspondences are stale.
    """

    def __init__(self, max_size: int = 30, reset_mm: float = 50.0):
        self.max_size = max_size
        self.reset_mm = reset_mm
        self.entries: list = []
        self._lock = threading.Lock()

    def add(
        self,
        obj_pts: np.ndarray,
        img_pts: np.ndarray,
        residual_px: float,
        single_frame_t: np.ndarray,
    ) -> None:
        with self._lock:
            if len(self.entries) >= 5:
                recent = np.stack([e["single_t"] for e in self.entries[-10:]])
                median_t = np.median(recent, axis=0)
                if np.linalg.norm(single_frame_t - median_t) * 1000 > self.reset_mm:
                    self.entries = []  # board/camera moved; reset
            self.entries.append(
                {
                    "obj": obj_pts.astype(np.float32).copy(),
                    "img": img_pts.astype(np.float32).copy(),
                    "n_markers": int(len(obj_pts) // 4),
                    "residual": float(residual_px),
                    "single_t": np.asarray(single_frame_t, dtype=np.float64).copy(),
                }
            )
            if len(self.entries) > self.max_size:
                self.entries = self.entries[-self.max_size :]

    def top_k_concatenated(self, k: int = 10):
        """Return (obj_concat, img_concat, used_count, mean_residual)."""
        with self._lock:
            if not self.entries:
                return None, None, 0, float("nan")
            sorted_e = sorted(
                self.entries, key=lambda e: (-e["n_markers"], e["residual"])
            )
            top = sorted_e[:k]
            obj = np.concatenate([e["obj"] for e in top], axis=0)
            img = np.concatenate([e["img"] for e in top], axis=0)
            return obj, img, len(top), float(np.mean([e["residual"] for e in top]))

    def stats(self) -> str:
        with self._lock:
            if not self.entries:
                return "no detections"
            n = len(self.entries)
            avg_m = float(np.mean([e["n_markers"] for e in self.entries]))
            avg_r = float(np.mean([e["residual"] for e in self.entries]))
            return f"hist {n}/{self.max_size} frames, avg {avg_m:.1f} markers, avg resid {avg_r:.2f} px"


def run_scene_autocal(
    camera_config_file: str,
    calibration_out: str,
    n_frames: int = 15,
    top_k: int = 10,
    max_wait_s: float = 60.0,
) -> bool:
    """Quick scene/ego re-calibration for `rd record` session start.

    Opens every role=="scene" camera at HD1080 (boards don't decode at HD720
    from scene distance), pools ``n_frames`` of board detections, solves the
    per-arm extrinsics + bimanual transform, merges into ``calibration_out``
    (existing wrist hand-eyes are preserved) and registers the result in the
    metadata DB. Cameras are CLOSED on return so the recorder can reopen them
    at HD720. No robots involved; safe before robot init.

    Non-fatal by design: any failure (camera busy, boards occluded) leaves
    the existing calibration in place and returns False. Measured cost on
    russet: ~9s (dominated by ZED open, the solve itself is <1s).
    """
    t0 = time.monotonic()
    try:
        cfg = json.loads(Path(camera_config_file).read_text())
        scene_names = [
            n
            for n, e in cfg.items()
            if isinstance(e, dict) and e.get("role") == "scene"
        ]
        if not scene_names:
            print("  [autocal] no role=scene cameras; skipped")
            return False

        exo1, exo2 = load_bimanual_configs()

        l1 = exo1.links["larger_coarse_board"]
        l2 = exo2.links["larger_coarse_board_arm2"]
        b1 = exo1.aruco_board_objects["larger_coarse_board"]
        b2 = exo2.aruco_board_objects["larger_coarse_board_arm2"]
        T1 = np.linalg.inv(link_to_aruco_transform(l1))
        T2 = np.linalg.inv(link_to_aruco_transform(l2))

        cams: Dict[str, dict] = {}
        try:
            for name in scene_names:
                serial = _scene_serial_from_config(camera_config_file, name)
                viz = _read_native_hd720_K(serial)
                time.sleep(1.0)  # settle USB before reopening (ZED race)
                cam, K, dist, W, H = _open_zed_native(serial, "HD1080")
                cams[name] = {
                    "cam": cam,
                    "K": K,
                    "dist": dist,
                    "K_viz": viz[0] if viz else None,
                    "viz_size": viz[1] if viz else None,
                    "h1": BoardPoseHistory(30),
                    "h2": BoardPoseHistory(30),
                    "n": 0,
                }

            deadline = time.monotonic() + max_wait_s
            while (
                any(c["n"] < n_frames for c in cams.values())
                and time.monotonic() < deadline
            ):
                for name, c in cams.items():
                    if c["n"] >= n_frames:
                        continue
                    bgr = _grab_bgr(c["cam"])
                    if bgr is None:
                        continue
                    a1, a2 = detect_and_split_boards(bgr)
                    solve_arm_frame(
                        bgr,
                        a1,
                        b1,
                        l1.board_length,
                        T1,
                        c["K"],
                        c["dist"],
                        c["h1"],
                        top_k,
                    )
                    solve_arm_frame(
                        bgr,
                        a2,
                        b2,
                        l2.board_length,
                        T2,
                        c["K"],
                        c["dist"],
                        c["h2"],
                        top_k,
                    )
                    c["n"] += 1
        finally:
            for c in cams.values():
                try:
                    c["cam"].close()
                except Exception:
                    pass

        result, T_rb = solve_scene_extrinsics(cams, b1, b2, l1, l2, top_k)
        handles: List[dict] = []
        for name in result:
            c = cams[name]
            handles.append(
                {
                    "name": name,
                    "K": c["K"],
                    "dist": c["dist"],
                    "K_viz": c["K_viz"],
                    "viz_size": c["viz_size"],
                }
            )

        if not result:
            print("  [autocal] nothing solved; keeping previous calibration")
            return False

        out = Path(calibration_out).expanduser()
        # Gate the session solve: the training data shows real few-mm moves
        # between sessions (accept those) but also bad solves -- an ego pose
        # that misses its own boards by 11 px, a bimanual transform 0.9 m off.
        from raiden._config import CALIBRATION_REFERENCE as _REF, rig_file as _rig_file

        prev = json.loads(out.read_text()) if out.exists() else None
        result, T_rb, keep_bimanual = _gate_session_solve(
            result, T_rb, _rig_file(_REF), prev
        )
        save_bimanual_calibration_json(
            result, handles, "HD1080", out, T_right_in_left=T_rb
        )
        if keep_bimanual and prev is not None and prev.get("bimanual_transform"):
            from raiden.calibration.base_frame import to_runtime as _to_runtime

            _cal = json.loads(out.read_text())
            _cal["bimanual_transform"] = _to_runtime(prev)["bimanual_transform"]
            out.write_text(json.dumps(_cal, indent=2))
        try:
            from raiden.db.database import get_db

            get_db().add_calibration_result(json.loads(out.read_text()), str(out))
        except Exception as _db_err:
            print(f"  [autocal] DB record skipped: {_db_err}")
        print(
            f"  [autocal] scene/ego extrinsics refreshed in "
            f"{time.monotonic() - t0:.1f}s -> {out}"
        )
        # Camera-placement drift vs the blessed reference: a bumped/moved
        # camera should be physically re-aimed (rd align), not just
        # silently recalibrated into a new position.
        from raiden._config import CALIBRATION_REFERENCE, rig_file

        diverged = check_reference_divergence(str(out), rig_file(CALIBRATION_REFERENCE))
        if diverged:
            # Hard stop — recording with a moved camera produces episodes
            # whose snapshots disagree with the blessed placement.
            raise SystemExit(
                f"\nRecording blocked: camera(s) moved vs the reference "
                f"placement: {', '.join(diverged)}.\n"
                f"Re-aim with `rd align`, recalibrate, then restart "
                f"recording.\n(Deliberate new placement? Bless it: "
                f"`rd calibrate --method=fidex --update-reference`.)"
            )
        return True
    except Exception as e:
        print(
            f"  [autocal] failed ({type(e).__name__}: {e}); "
            "keeping previous calibration"
        )
        return False


def _scene_cam_T(cal: dict, name: str) -> Optional[np.ndarray]:
    """Camera pose in left_arm_base (runtime base frame) from a calibration dict, or None."""
    from raiden.calibration.base_frame import RUNTIME, camera_in_left

    if cal.get("cameras", {}).get(name, {}).get("hand_eye_calibration"):
        return None
    return camera_in_left(cal, name, RUNTIME)


def _gate_session_solve(
    result: dict,
    T_rb: Optional[np.ndarray],
    reference_file: str,
    previous: Optional[dict],
    max_resid_px: float = 2.5,
    min_frames: int = 5,
    max_move_mm: float = 30.0,
    max_bimanual_mm: float = 15.0,
    max_bimanual_deg: float = 1.5,
):
    """Drop cameras whose session solve is not trustworthy (they keep their previous pose) and decide whether the
    bimanual transform may be updated. Trustworthy = both boards in >= min_frames frames, fused residual <=
    max_resid_px, and within max_move_mm (table points between the arms) of the blessed reference; the bimanual
    transform (arms are bolted down) must stay within max_bimanual_mm / max_bimanual_deg of it.
    Returns (result, T_rb or None, keep_previous_bimanual)."""
    from raiden.calibration.base_frame import (
        LEGACY,
        camera_in_left,
        right_in_left,
    )

    ref_path = Path(reference_file).expanduser()
    ref = json.loads(ref_path.read_text()) if ref_path.exists() else previous
    grid = np.array(
        [
            [x, y, 0.0, 1.0]
            for x in np.linspace(0.15, 0.55, 9)
            for y in np.linspace(-0.55, -0.05, 11)
        ]
    )
    kept = {}
    for name, r in result.items():
        why = []
        if min(r.get("n_used_arm1", 0), r.get("n_used_arm2", 0)) < min_frames:
            why.append("one board barely seen")
        if (
            not np.isfinite(r.get("fused_resid_px", float("nan")))
            or r["fused_resid_px"] > max_resid_px
        ):
            why.append(f"fused residual {r.get('fused_resid_px', float('nan')):.2f}px")
        T_ref = camera_in_left(ref, name, LEGACY) if ref else None
        if T_ref is not None and r.get("T_cam_in_arm2_base") is not None:
            T_new = np.asarray(r["T_cam_in_arm2_base"])
            pc = (np.linalg.inv(T_ref) @ grid.T).T
            moved = float(
                np.median(np.linalg.norm((T_new @ pc.T).T[:, :3] - grid[:, :3], axis=1))
                * 1000
            )
            if moved > max_move_mm:
                why.append(
                    f"{moved:.0f} mm from the reference on the work area (moved? re-aim and re-bless)"
                )
        if why:
            print(f"  [autocal] {name}: kept the previous pose ({'; '.join(why)})")
        else:
            kept[name] = r
    keep_bimanual = False
    T_ref_rl = right_in_left(ref, LEGACY) if ref else None
    if T_rb is not None and T_ref_rl is not None:
        d = np.linalg.inv(T_ref_rl) @ np.asarray(T_rb)
        mm = float(np.linalg.norm(d[:3, 3]) * 1000)
        deg = float(
            np.degrees(np.arccos(np.clip((np.trace(d[:3, :3]) - 1) / 2, -1, 1)))
        )
        if mm > max_bimanual_mm or deg > max_bimanual_deg:
            print(
                f"  [autocal] bimanual transform: session solve {mm:.0f} mm / {deg:.1f} deg from the reference; kept the previous one"
            )
            T_rb, keep_bimanual = None, True
    if not kept:
        keep_bimanual = True
    return kept, T_rb, keep_bimanual


def check_reference_divergence(
    calibration_file: str,
    reference_file: str,
    max_div_m: float = 0.10,
    max_div_deg: float = 10.0,
) -> List[str]:
    """Compare the fresh calibration against the blessed reference placement.

    If no reference exists yet, the current calibration becomes the
    reference (first calibration blesses the camera placement).

    Divergence per scene camera = the camera's pose delta vs the reference,
    both components (a camera pivoted in place has near-zero translation of
    the scene but is aimed way off):
      * translation: position delta of the left-base origin in the camera
      * rotation: relative angle between the two camera orientations
    Returns the camera names diverging by >= ``max_div_m`` OR
    ``max_div_deg`` (empty = all good) and prints a realign instruction.
    """
    cal_path = Path(calibration_file).expanduser()
    ref_path = Path(reference_file).expanduser()
    if not cal_path.exists():
        return []
    if not ref_path.exists():
        # First-ever calibration: bless it — into the USER rig-config dir
        # (never the repo checkout).
        from raiden._config import CALIBRATION_REFERENCE, rig_file_for_write

        bless = Path(rig_file_for_write(CALIBRATION_REFERENCE))
        bless.write_text(cal_path.read_text())
        print(
            f"  [reference] first calibration blessed as camera-placement "
            f"reference -> {bless}"
        )
        return []

    cal = json.loads(cal_path.read_text())
    ref = json.loads(ref_path.read_text())
    diverged: List[str] = []
    for name in cal.get("cameras", {}):
        T_now = _scene_cam_T(cal, name)
        T_ref = _scene_cam_T(ref, name)
        if T_now is None or T_ref is None:
            continue  # wrist/hand-eye records or cams absent from reference
        # Translation: board (left-base origin) position in the camera.
        p_ref = np.linalg.inv(T_ref)[:3, 3]
        p_now = np.linalg.inv(T_now)[:3, 3]
        div_m = float(np.linalg.norm(p_now - p_ref))
        # Rotation: relative angle between camera orientations.
        dR = T_ref[:3, :3].T @ T_now[:3, :3]
        div_deg = float(
            np.degrees(np.arccos(np.clip((np.trace(dR) - 1) / 2, -1.0, 1.0)))
        )
        if div_m >= max_div_m or div_deg >= max_div_deg:
            diverged.append(name)
            print(
                f"\n  {'!' * 62}\n"
                f"  !  {name}: diverged {div_m * 100:.1f}cm / "
                f"{div_deg:.1f}deg from the reference placement.\n"
                f"  !  The camera has moved. Re-aim it with:\n"
                f"  !      rd align\n"
                f"  !  (or bless the new placement: rd calibrate "
                f"--update-reference)\n"
                f"  {'!' * 62}"
            )
        else:
            print(
                f"  [reference] {name}: {div_m * 100:.1f}cm / "
                f"{div_deg:.1f}deg from reference "
                f"(< {max_div_m * 100:.0f}cm / {max_div_deg:.0f}deg) ok"
            )
    return diverged


def run_align(
    camera_config_file: str,
    calibration_file: str,
    vis_port: int = 9877,
    green_mm: float = 10.0,
    green_deg: float = 5.0,
    hz: float = 3.0,
    zoom: bool = True,
    arms: bool = False,
    arms_mm: float = 5.0,
    arms_fwd_mm: float = 10.0,
) -> None:
    """`rd align`: align the station to its reference configuration.

    Per role=scene camera: draws the GHOST board grids where the reference
    calibration says the boards should appear (blue), detects where they
    actually are on live frames, and draws the detected outlines colored by
    pose error — amber (far) -> green (aligned, within green_mm / green_deg
    of the reference). Physically nudge the camera until green, or use it as
    a quick health check before a session.

    Arm placement: the arms stand on the same surface, so height is ignored
    and two numbers remain, worked from the LEFT board in the left base frame
    (+x forward, +y left): LEFT-RIGHT, the spacing between the board centers
    (the important one, within arms_mm), and FWD-BACK, the right board's
    forward offset vs the reference (within arms_fwd_mm). A camera that sees
    both boards in one frame measures them; they don't depend on where the
    camera is, so a mismatch means an ARM moved (re-aiming won't fix it). The
    left arm is the anchor: the hints say how to move the RIGHT arm. Shown on
    each panel and in the 3D view as an L: a left-right arrow from the left
    board, a forward-back arrow at its tip.

    ``arms=True`` is the first step of a station setup: only the spacing is
    shown (no camera ghosts or errors; the cameras need not be aligned yet,
    just see both boards), with a live readout in the terminal too. Then
    align the cameras without it.

    The 3D view shows the rig in the left-arm-base frame: the two boards'
    reference placement (gray), the right board's live outline, and per
    camera its REFERENCE frustum (blue) and LIVE frustum.

    Cameras only (HD1080 for board decode), no robots. Ctrl-C to exit.
    """
    import rerun as rr
    from raiden.viz_utils import start_web_viewer

    cal = json.loads(Path(calibration_file).expanduser().read_text())
    cfg = json.loads(Path(camera_config_file).read_text())
    scene_names = [
        n for n, e in cfg.items() if isinstance(e, dict) and e.get("role") == "scene"
    ]

    exo1, exo2 = load_bimanual_configs()
    l1 = exo1.links["larger_coarse_board"]
    l2 = exo2.links["larger_coarse_board_arm2"]
    b1 = exo1.aruco_board_objects["larger_coarse_board"]
    b2 = exo2.aruco_board_objects["larger_coarse_board_arm2"]
    T_l2a_1 = link_to_aruco_transform(l1)  # board pose in arm1 base
    T_l2a_2 = link_to_aruco_transform(l2)
    blen_of = {"arm1": l1.board_length, "arm2": l2.board_length}

    # Reference: where each board should be IN THE CAMERA, derived from the
    # plain scene record (cam pose in left_arm_base — the schema BOTH
    # calibrate methods write) + the bimanual transform for the arm-1 board:
    #   T_board2_in_cam = inv(T_cam_in_left) @ T_board2_in_left
    #   T_board1_in_cam = inv(T_cam_in_left) @ T_right_in_left @ T_board1_in_right
    from raiden.calibration.base_frame import LEGACY, camera_in_left, right_in_left

    # the board offsets live in the calibration model's base frame: read the
    # stored poses in that frame whatever frame the file is in
    T_right_in_left = right_in_left(cal, LEGACY)
    if arms and T_right_in_left is None:
        print(
            f"  [arms] {calibration_file} has no bimanual transform, so there is "
            "no reference spacing; align against calibration_reference.json "
            "(or --calibration-file) instead."
        )
        return
    refs: Dict[str, dict] = {}
    cam_ref_T: Dict[str, np.ndarray] = {}  # reference cam pose in left base (3D view)
    for name in scene_names:
        T_cam_in_left = camera_in_left(cal, name, LEGACY)
        if T_cam_in_left is None:
            if arms and T_right_in_left is not None:
                # arms mode needs no camera reference, only the board model
                T_cam_in_left = np.eye(4)
            else:
                print(
                    f"  [align] {name}: no reference extrinsics in "
                    f"{calibration_file}; skipped"
                )
                continue
        T_left_in_cam = np.linalg.inv(T_cam_in_left)
        r = {"arm2": T_left_in_cam @ T_l2a_2}
        if T_right_in_left is not None:
            r["arm1"] = T_left_in_cam @ T_right_in_left @ T_l2a_1
        refs[name] = r
        cam_ref_T[name] = T_cam_in_left
    if not refs:
        print("  [align] nothing to align — run a calibration first.")
        return

    # Arm placement, worked from the LEFT board in the left base frame (+x
    # forward, the way the arm reaches; +y left); height is ignored (one
    # surface). The right board's center is taken into the left base through
    # the LEFT board's solve. Left-right only picks up the cosine of that
    # solve's angle error (< 0.5 mm at 3 deg over 24 cm); forward-back picks
    # up its sine (~4 mm per degree), hence its looser tolerance.
    c_left = T_l2a_2[:3, 3]
    T_b1_ref = T_right_in_left @ T_l2a_1 if T_right_in_left is not None else None
    if T_b1_ref is not None:
        c1_ref = T_b1_ref[:3, 3]
        ref_sp_mm = float(c_left[1] - c1_ref[1]) * 1000.0  # left-right spacing
    else:
        c1_ref, ref_sp_mm = None, None

    def _placement_mm(T_b2_in_cam: np.ndarray, T_b1_in_cam: np.ndarray):
        """(left-right spacing, forward offset vs reference) of the right board."""
        c1 = (T_l2a_2 @ np.linalg.inv(T_b2_in_cam) @ T_b1_in_cam)[:3, 3]
        return (
            float(c_left[1] - c1[1]) * 1000.0,
            float(c1[0] - c1_ref[0]) * 1000.0,
        )

    def _lr_hint(d_mm: float) -> str:
        if abs(d_mm) <= arms_mm:
            return "ALIGNED"
        return f"RIGHT ARM {'APART' if d_mm < 0 else 'CLOSER'} {abs(d_mm):.0f} MM"

    def _fb_hint(f_mm: float) -> str:
        if abs(f_mm) <= arms_fwd_mm:
            return "ALIGNED"
        return f"RIGHT ARM {'BACK' if f_mm > 0 else 'FORWARD'} {abs(f_mm):.0f} MM"

    def _placement_rgb(d_mm: float, f_mm: float):
        return _ramp_rgb(max(abs(d_mm) / arms_mm, abs(f_mm) / arms_fwd_mm), 1.0)

    start_web_viewer("align", web_port=vis_port)
    # Stack the camera panels VERTICALLY (wide crops read better stacked);
    # the 3D rig view sits beside them.
    try:
        import rerun.blueprint as rrb

        panels = rrb.Vertical(
            *[rrb.Spatial2DView(origin=f"align/{n}", name=n) for n in refs]
        )
        layout = rrb.Horizontal(
            rrb.Spatial3DView(
                origin="world",
                name="3D Rig",
                background=[240, 240, 240],
            ),
            panels,
        )
        rr.send_blueprint(
            rrb.Blueprint(
                layout,
                rrb.BlueprintPanel(expanded=False),
                rrb.SelectionPanel(expanded=False),
                rrb.TimePanel(expanded=False),
            )
        )
    except Exception as _bpe:
        print(f"  [align] blueprint failed ({_bpe}); viewer auto-layout")

    # Static scene in the left-arm-base frame: world axes, the two base
    # boards' reference placement as outlined squares, and each camera's
    # REFERENCE pose as a blue frustum. The right board's live outline, the
    # spacing arrows and the LIVE frustums are re-logged per step below.
    rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    rr.log(
        "world/axes",
        rr.Arrows3D(
            vectors=[[0.15, 0, 0], [0, 0.15, 0], [0, 0, 0.15]],
            colors=[[255, 60, 60], [60, 255, 60], [60, 60, 255]],
            labels=["x", "y", "z"],
        ),
        static=True,
    )

    def _board_strip(T_board_in_left: np.ndarray, blen: float) -> np.ndarray:
        corners = np.array(
            [
                [-blen / 2, -blen / 2, 0],
                [+blen / 2, -blen / 2, 0],
                [+blen / 2, +blen / 2, 0],
                [-blen / 2, +blen / 2, 0],
                [-blen / 2, -blen / 2, 0],
            ]
        )
        return (T_board_in_left[:3, :3] @ corners.T + T_board_in_left[:3, 3:4]).T

    rr.log(
        "world/board_arm2",
        rr.LineStrips3D(
            [_board_strip(T_l2a_2, l2.board_length)], colors=[[120, 120, 120]]
        ),
        static=True,
    )
    if T_b1_ref is not None:
        rr.log(
            "world/board_arm1",
            rr.LineStrips3D(
                [_board_strip(T_b1_ref, l1.board_length)],
                colors=[[120, 120, 120]],
            ),
            static=True,
        )

    def _log_spacing(pl: Optional[tuple]) -> None:
        """The placement as an L: a left-right arrow from the left board's
        center as long as the spacing, then a forward-back arrow at its tip
        for the forward offset; the right board's live outline at the end."""
        if ref_sp_mm is None:
            return
        if pl is None:
            rr.log("world/board_arm1/live", rr.Clear(recursive=False))
            rr.log("world/spacing_fwd", rr.Clear(recursive=False))
            sp, rgb = ref_sp_mm, [120, 120, 120]
            label = f"REF {ref_sp_mm / 10:.1f} CM"
        else:
            sp, fb = pl
            d = sp - ref_sp_mm
            rgb = list(_ramp_rgb(abs(d), arms_mm))
            label = f"{sp / 10:.1f} CM  {round(d):+d} MM"  # no "-0"
            T = T_b1_ref.copy()
            T[0, 3] += fb / 1000.0
            T[1, 3] -= d / 1000.0
            rr.log(
                "world/board_arm1/live",
                rr.LineStrips3D(
                    [_board_strip(T, l1.board_length)],
                    colors=[list(_placement_rgb(d, fb))],
                    radii=0.003,
                ),
            )
            tip = np.array([c1_ref[0], c_left[1] - sp / 1000.0, c1_ref[2]])
            if abs(fb) >= 1.0:
                rr.log(
                    "world/spacing_fwd",
                    rr.Arrows3D(
                        origins=[tip],
                        vectors=[[fb / 1000.0, 0.0, 0.0]],
                        colors=[list(_ramp_rgb(abs(fb), arms_fwd_mm))],
                        labels=[f"{round(fb):+d} MM FWD"],
                        radii=0.003,
                    ),
                )
            else:
                rr.log("world/spacing_fwd", rr.Clear(recursive=False))
        rr.log(
            "world/spacing",
            rr.Arrows3D(
                origins=[c_left],
                vectors=[[0.0, -sp / 1000.0, 0.0]],
                colors=[rgb],
                labels=[label],
                radii=0.003,
            ),
        )

    def _err_color(dt_mm: float, dr_deg: float):
        """BGR ramp for the detected board: AMBER (far) -> GREEN (aligned).

        Single-hue ramp instead of red/green: red implies failure, but a
        30mm offset is just distance-to-go. The reference stays neutral
        blue so only ONE colored element carries the state."""
        s = max(dt_mm / green_mm, dr_deg / green_deg)
        return _ramp_rgb(s, 1.0)[::-1]

    def _frustum_strips(T_cam_in_left, K, W, H, depth: float = 0.25):
        """Camera frustum wireframe in the left-base frame: four rays from
        the center through the image corners + the far rectangle."""
        Kinv = np.linalg.inv(K)
        corners_px = np.array([[0, 0, 1], [W, 0, 1], [W, H, 1], [0, H, 1]], float)
        far = (Kinv @ corners_px.T).T
        far = far / far[:, 2:3] * depth
        R, t = T_cam_in_left[:3, :3], T_cam_in_left[:3, 3]
        far_w = (R @ far.T).T + t
        strips = [np.array([t, f]) for f in far_w]
        strips.append(np.vstack([far_w, far_w[:1]]))
        return strips

    def _board_px(T_board_in_cam, blen, K):
        L = blen / 2
        return _project_board_pts(
            np.array([[-L, -L, 0], [+L, -L, 0], [+L, +L, 0], [-L, +L, 0]]),
            T_board_in_cam,
            K,
        )

    cams: Dict[str, dict] = {}
    try:
        for name in refs:
            serial = _scene_serial_from_config(camera_config_file, name)
            cam, K, dist, W, H = _open_zed_native(serial, "HD1080")
            cams[name] = {"cam": cam, "K": K, "dist": dist, "W": W, "H": H}
            if not arms:
                rr.log(
                    f"world/cameras/{name}/reference",
                    rr.LineStrips3D(
                        _frustum_strips(cam_ref_T[name], K, W, H),
                        colors=[list(_BLUE)],
                    ),
                    static=True,
                )
        if arms:
            print(
                f"\n  [arms] place the right arm so its board center is "
                f"{ref_sp_mm / 10:.1f}cm right of the left board's (within "
                f"{arms_mm:.0f}mm) and matches the reference front-to-back "
                f"(within {arms_fwd_mm:.0f}mm); the left arm stays put. The "
                f"cameras need not be aligned, just see both boards. Then run "
                f"`rd align` (without --arms) to align the cameras. Ctrl-C to exit.\n"
            )
        else:
            print(
                f"\n  [align] green when Δt<{green_mm:.0f}mm and "
                f"Δr<{green_deg:.1f}° vs {Path(calibration_file).name}. "
                f"Ctrl-C to exit."
            )
            if ref_sp_mm is not None:
                print(
                    f"  [align] arm placement from the left board: left-right "
                    f"{ref_sp_mm / 10:.1f}cm (ok within {arms_mm:.0f}mm), "
                    f"fwd-back ok within {arms_fwd_mm:.0f}mm.\n"
                )
        _log_spacing(None)
        # The placement comes from ONE camera: the one that sees the boards
        # largest. A far camera at a low angle misjudges the boards' depth,
        # which scales the spacing (on russet the scene camera read +15 mm
        # where the close, top-down ego read +2 mm).
        spacing_cam: Optional[str] = None
        step = 0
        while True:
            t0 = time.monotonic()
            # per camera this step: (board size in px, (spacing, fwd), name)
            sp_live: List[tuple] = []
            for name, c in cams.items():
                bgr = _grab_bgr(c["cam"])
                if bgr is None:
                    continue
                ann = bgr.copy()
                a1, a2 = detect_and_split_boards(bgr)
                rows: List[list] = []  # HUD rows: [(text, rgb[, tag])...]
                crop_pts: List[np.ndarray] = []
                live_cam_T = None  # live cam pose in left base (3D view)
                live_clr = None
                board_in_cam: Dict[str, np.ndarray] = {}
                for arm, est, board, blen, T_l2a in (
                    ("arm1", a1, b1, l1.board_length, T_l2a_1),
                    ("arm2", a2, b2, l2.board_length, T_l2a_2),
                ):
                    T_ref = refs[name].get(arm)
                    if T_ref is None:
                        continue
                    if not arms:
                        # Ghost: reference board as a blue grid.
                        _draw_reference_grid(ann, T_ref, blen, c["K"])
                        ref_px = _board_px(T_ref, blen, c["K"])
                        if ref_px is not None:
                            crop_pts.append(ref_px)
                    # LIVE single-frame solve — a fresh history each frame so
                    # the outline tracks camera motion instantly (a pooled
                    # history would average stale pre-move frames and lag).
                    hist = BoardPoseHistory(1)
                    r = solve_arm_frame(
                        bgr,
                        est,
                        board,
                        blen,
                        np.linalg.inv(T_l2a),
                        c["K"],
                        c["dist"],
                        hist,
                        top_k=1,
                    )
                    if r is None:
                        if not arms:
                            rows.append([(arm.upper(), _INK), ("board not seen", _DIM)])
                        continue
                    T_now = np.linalg.inv(r["T_cam_in_arm_base"]) @ T_l2a
                    board_in_cam[arm] = T_now
                    now_px = _board_px(T_now, blen, c["K"])
                    if now_px is not None:
                        crop_pts.append(now_px)
                    if arms:
                        continue
                    d = np.linalg.inv(T_ref) @ T_now
                    dt_mm = float(np.linalg.norm(d[:3, 3])) * 1000.0
                    dr_deg = float(
                        np.degrees(
                            np.arccos(np.clip((np.trace(d[:3, :3]) - 1) / 2, -1, 1))
                        )
                    )
                    # Single-frame PnP carries ~5mm/2deg of noise — enough to
                    # flicker the ALIGNED verdict at the threshold. Judge on a
                    # rolling MEDIAN of recent frames; reset the window when
                    # the error jumps (real camera motion) so tracking stays
                    # instant while a steady camera reads steady.
                    win = c.setdefault("_err_win", {}).setdefault(arm, [])
                    if (
                        win
                        and abs(dt_mm - float(np.median([w[0] for w in win])))
                        > 3 * green_mm
                    ):
                        win.clear()
                    win.append((dt_mm, dr_deg))
                    del win[:-7]
                    dt_med = float(np.median([w[0] for w in win]))
                    dr_med = float(np.median([w[1] for w in win]))
                    _clr = _err_color(dt_med, dr_med)
                    # Live cam pose in the LEFT base for the 3D frustum.
                    # arm2's board sits in the left base already; arm1's
                    # solve is in the right base -> rebase. Prefer arm2
                    # (no bimanual-transform error stacked on top).
                    if arm == "arm2" or live_cam_T is None:
                        T_cam = r["T_cam_in_arm_base"]
                        if arm == "arm1" and T_right_in_left is not None:
                            T_cam = T_right_in_left @ T_cam
                        live_cam_T = T_cam
                        live_clr = _clr[::-1]  # BGR->RGB
                    _draw_detected_board(ann, T_now, blen, c["K"], _clr)
                    ok = dt_med <= green_mm and dr_med <= green_deg
                    row = [
                        (arm.upper(), _INK),
                        (f"Δt {dt_med:5.1f} mm", _INK),
                        (f"Δr {dr_med:4.1f}°", _INK),
                    ]
                    if ok:
                        row.append(("ALIGNED", _GREEN, True))
                    else:
                        _draw_move_hint(ann, T_ref, T_now, c["K"], _clr)
                        # depth: + -> board farther than reference -> move closer
                        dz_mm = (T_now[2, 3] - T_ref[2, 3]) * 1000.0
                        if abs(dz_mm) > 10:
                            way = "CLOSER" if dz_mm > 0 else "BACK"
                            row.append((f"{way} {abs(dz_mm):.0f} MM", _clr[::-1], True))
                    rows.append(row)
                # Arm spacing from this frame's two solves, with the same
                # rolling median + jump reset as the board errors.
                if ref_sp_mm is not None:
                    if "arm1" in board_in_cam and "arm2" in board_in_cam:
                        lr, fb = _placement_mm(
                            board_in_cam["arm2"], board_in_cam["arm1"]
                        )
                        win = c.setdefault("_err_win", {}).setdefault("spacing", [])
                        if win and (
                            abs(lr - float(np.median([w[0] for w in win])))
                            > 3 * arms_mm
                            or abs(fb - float(np.median([w[1] for w in win])))
                            > 3 * arms_fwd_mm
                        ):
                            win.clear()
                        win.append((lr, fb))
                        del win[:-7]
                        sp_med = float(np.median([w[0] for w in win]))
                        fb_med = float(np.median([w[1] for w in win]))
                        px = [
                            _board_px(board_in_cam[a], blen_of[a], c["K"])
                            for a in ("arm1", "arm2")
                        ]
                        size = min(
                            (
                                float(cv2.contourArea(p.astype(np.float32)))
                                if p is not None
                                else 0.0
                            )
                            for p in px
                        )
                        sp_live.append((size, (sp_med, fb_med), name))
                        d_sp = sp_med - ref_sp_mm
                        main = spacing_cam in (None, name)
                        ink = _INK if main else _DIM
                        if main:
                            lr_hint, fb_hint = _lr_hint(d_sp), _fb_hint(fb_med)
                            lr_rgb = _ramp_rgb(abs(d_sp), arms_mm)
                            fb_rgb = _ramp_rgb(abs(fb_med), arms_fwd_mm)
                            sp_rgb = _placement_rgb(d_sp, fb_med)
                        else:
                            lr_hint, fb_hint = f"USING {spacing_cam.upper()}", None
                            lr_rgb = fb_rgb = sp_rgb = _DIM
                        if arms:
                            for arm, T in board_in_cam.items():
                                _draw_detected_board(
                                    ann, T, blen_of[arm], c["K"], sp_rgb[::-1]
                                )
                        _draw_board_link(
                            ann,
                            board_in_cam["arm2"],
                            board_in_cam["arm1"],
                            c["K"],
                            sp_rgb[::-1],
                        )
                        rows.append(
                            [
                                ("LEFT-RIGHT", _INK),
                                (f"{sp_med / 10:5.1f} cm", ink),
                                (f"ref {ref_sp_mm / 10:.1f}", _DIM),
                                (f"{d_sp:+5.1f} mm", ink),
                                (lr_hint, lr_rgb, True),
                            ]
                        )
                        rows.append(
                            [("FWD-BACK", _INK), (f"{fb_med:+5.1f} mm", ink)]
                            + ([(fb_hint, fb_rgb, True)] if fb_hint else [])
                        )
                    else:
                        c.get("_err_win", {}).pop("spacing", None)
                        if arms:
                            for arm, T in board_in_cam.items():
                                _draw_detected_board(
                                    ann, T, blen_of[arm], c["K"], _DIM[::-1]
                                )
                        rows.append(
                            [("ARMS", _INK), ("need both boards in view", _DIM)]
                        )
                # monospace: pad the row labels to one column
                lab_w = max((len(r[0][0]) for r in rows), default=0)
                rows = [
                    [(r[0][0].ljust(lab_w),) + tuple(r[0][1:])] + r[1:] for r in rows
                ]
                if live_cam_T is not None:
                    rr.set_time("step", sequence=step)
                    rr.log(
                        f"world/cameras/{name}/live",
                        rr.LineStrips3D(
                            _frustum_strips(live_cam_T, c["K"], c["W"], c["H"]),
                            colors=[list(live_clr)],
                        ),
                    )
                # Zoom to the boards: crop around reference + detected board
                # extents. Pad by ONE projected board size (per-board bbox,
                # not the union span): the physical board + mount extend
                # beyond the marker grid, and that overhang scales with how
                # large the board appears (big for close-up ego, small for
                # scene) — a fixed fraction of the union clipped board edges.
                if crop_pts and zoom:
                    board_dim = max(
                        float(max(np.ptp(p[:, 0]), np.ptp(p[:, 1]))) for p in crop_pts
                    )
                    pts = np.concatenate(crop_pts, axis=0)
                    x0, y0 = pts.min(axis=0)
                    x1, y1 = pts.max(axis=0)
                    pad = 1.0 * board_dim + 40
                    x0 = int(max(0, x0 - pad))
                    y0 = int(max(0, y0 - pad))
                    x1 = int(min(c["W"], x1 + pad))
                    y1 = int(min(c["H"], y1 + pad))
                    if x1 - x0 > 50 and y1 - y0 > 50:
                        ann = ann[y0:y1, x0:x1]
                if ann.shape[1] > 1280:
                    s = 1280 / ann.shape[1]
                    ann = cv2.resize(
                        ann, (1280, int(ann.shape[0] * s)), interpolation=cv2.INTER_AREA
                    )
                ann = _draw_hud(ann, f"{name} · arms" if arms else name, rows)
                ok_enc, jpg = cv2.imencode(".jpg", ann, [cv2.IMWRITE_JPEG_QUALITY, 85])
                if ok_enc:
                    rr.set_time("step", sequence=step)
                    rr.log(
                        f"align/{name}",
                        rr.EncodedImage(
                            contents=jpg.tobytes(), media_type="image/jpeg"
                        ),
                    )
            rr.set_time("step", sequence=step)
            best = max(sp_live) if sp_live else None
            pl_all = best[1] if best else None
            spacing_cam = best[2] if best else None
            _log_spacing(pl_all)
            if arms:
                if pl_all is None:
                    msg = "need both boards in one camera's view"
                else:
                    d_sp = pl_all[0] - ref_sp_mm
                    msg = (
                        f"left-right {pl_all[0] / 10:5.1f}cm ({d_sp:+5.1f}mm) "
                        f"{_lr_hint(d_sp)} | fwd-back {pl_all[1]:+5.1f}mm "
                        f"{_fb_hint(pl_all[1])}  [{spacing_cam}]"
                    )
                print(f"\r  [arms] {msg}".ljust(110), end="", flush=True)
            step += 1
            time.sleep(max(0.0, 1.0 / hz - (time.monotonic() - t0)))
    except KeyboardInterrupt:
        print("\n  [align] exiting.")
    finally:
        for c in cams.values():
            try:
                c["cam"].close()
            except Exception:
                pass


def _project_board_pts(pts_board, T_aruco_in_cam, K):
    """Project board-frame 3D points into pixels; None if behind camera."""
    pts_cam = (T_aruco_in_cam[:3, :3] @ pts_board.T + T_aruco_in_cam[:3, 3:4]).T
    if (pts_cam[:, 2] <= 1e-3).any():
        return None
    return (K @ (pts_cam / pts_cam[:, 2:3]).T).T[:, :2].astype(np.int32)


# Interface palette. ONE colored element carries state (the detected
# board, amber->green); the reference is blue — the SAME blue in the 2D
# overlay and the 3D reference frustum, readable on camera frames (dark
# under-stroke) and on the light 3D background, and never mistaken for a
# verdict.
# Panel palette: the Raiden 2.0 site's dark theme (TRI-ML/raiden-website
# public/style.css), RGB: paper, ink, dim text, hairline, red accent,
# sim/reference blue, and the policy green/amber used for the aligned /
# distance-to-go ramp.
_PAPER = (15, 16, 19)
_INK = (240, 239, 234)
_DIM = (160, 159, 153)
_LINE = (43, 44, 47)
_RED = (255, 45, 85)
_BLUE = (77, 143, 245)
_GREEN = (67, 194, 124)
_AMBER = (240, 168, 26)
_CLR_REF_RGB = _BLUE
_CLR_REF = _CLR_REF_RGB[::-1]  # BGR for OpenCV drawing


def _ramp_rgb(err: float, tol: float):
    """GREEN within tol, else AMBER blending in by 3 x tol (RGB)."""
    if err <= tol:
        return _GREEN
    s = min((err - tol) / (2 * tol), 1.0)
    return tuple(int(g + (a - g) * s) for g, a in zip(_GREEN, _AMBER))


_HUD_FONTS: Dict[int, object] = {}


def _hud_font(size: int):
    """The site's mono face (Share Tech Mono) if installed, else a system mono."""
    if size not in _HUD_FONTS:
        from PIL import ImageFont

        font = None
        for name in (
            "ShareTechMono-Regular.ttf",
            "DejaVuSansMono.ttf",
            "NotoSansMono-Regular.ttf",
        ):
            try:
                font = ImageFont.truetype(name, size)
                break
            except OSError:
                continue
        _HUD_FONTS[size] = font or ImageFont.load_default(size)
    return _HUD_FONTS[size]


def _draw_hud(img_bgr, title: str, rows):
    """Panel header in the Raiden 2.0 site style, on a paper band ABOVE the
    image (never over the boards). Small crops are scaled up first so the
    text stays readable.

    A red-square uppercase mono title over the site's ink + red rule, then
    one mono line per row; ink corner brackets frame the band. A row is a
    list of (text, rgb) segments; (text, rgb, True) is drawn as an outlined
    tag (the site's .tag)."""
    from PIL import Image, ImageDraw

    if img_bgr.shape[1] < 960:
        s = 960 / img_bgr.shape[1]
        img_bgr = cv2.resize(
            img_bgr,
            (960, round(img_bgr.shape[0] * s)),
            interpolation=cv2.INTER_LINEAR,
        )
    S = 20
    f = _hud_font(S)
    pad, gap, lh, tag_px = 14, 14, 30, 7
    probe = ImageDraw.Draw(Image.new("RGB", (1, 1)))

    def seg_w(seg) -> float:
        w = probe.textlength(seg[0], font=f)
        return w + 2 * tag_px if len(seg) > 2 and seg[2] else w

    title = title.upper()
    track = 2.5
    widths = [S + sum(probe.textlength(ch, font=f) + track for ch in title)]
    widths += [sum(seg_w(s) for s in row) + gap * (len(row) - 1) for row in rows]
    W = max(img_bgr.shape[1], int(max(widths) + 2 * pad))
    band = int(pad + lh + 10 + lh * len(rows) + pad // 2)

    im = Image.new("RGB", (W, band + img_bgr.shape[0]), _PAPER)
    im.paste(Image.fromarray(np.ascontiguousarray(img_bgr[:, :, ::-1])), (0, band))
    d = ImageDraw.Draw(im)
    d.line([(0, band - 1), (W, band - 1)], fill=_LINE, width=1)
    bk = 12
    d.line([(1, bk), (1, 1), (bk, 1)], fill=_INK, width=2)
    d.line(
        [(W - 2, band - bk), (W - 2, band - 2), (W - bk, band - 2)], fill=_INK, width=2
    )
    # title: red square + tracked uppercase mono
    tx, ty = pad, pad
    sq = 9
    d.rectangle(
        [tx, ty + (S - sq) // 2 + 2, tx + sq, ty + (S - sq) // 2 + 2 + sq], fill=_RED
    )
    x = tx + sq + 10
    for ch in title:
        d.text((x, ty), ch, font=f, fill=_INK)
        x += probe.textlength(ch, font=f) + track
    # the site's header rule: ink, then a red accent
    ry = ty + lh
    d.line([(tx, ry), (tx + 336 * 0.75, ry)], fill=_INK, width=2)
    d.line([(tx + 336 * 0.75, ry), (tx + 384 * 0.75, ry)], fill=_RED, width=2)
    y = ry + 12
    for row in rows:
        x = tx
        for seg in row:
            text, rgb = seg[0], tuple(int(v) for v in seg[1])
            w = seg_w(seg)
            if len(seg) > 2 and seg[2]:
                d.rectangle([x, y - 3, x + w, y + S + 3], outline=rgb, width=1)
                d.text((x + tag_px, y), text, font=f, fill=rgb)
            else:
                d.text((x, y), text, font=f, fill=rgb)
            x += w + gap
        y += lh
    return np.asarray(im)[:, :, ::-1].copy()


def _draw_board_link(img, T_left_in_cam, T_right_in_cam, K, color):
    """Double-headed arrow between the two detected board centers."""
    c_l = _project_board_pts(np.zeros((1, 3)), T_left_in_cam, K)
    c_r = _project_board_pts(np.zeros((1, 3)), T_right_in_cam, K)
    if c_l is None or c_r is None:
        return img
    a, b = tuple(c_l[0]), tuple(c_r[0])
    for p, q in ((a, b), (b, a)):
        cv2.arrowedLine(img, p, q, (30, 30, 30), 6, cv2.LINE_AA, tipLength=0.04)
    for p, q in ((a, b), (b, a)):
        cv2.arrowedLine(img, p, q, color, 3, cv2.LINE_AA, tipLength=0.04)
    return img


def _draw_reference_grid(img, T_aruco_in_cam, board_length, K, n: int = 3, color=None):
    """Reference-board GHOST as an n x n grid — reference blue with a dark
    under-stroke, visually distinct from the state-colored detected board.
    3x3 cells matching the physical 3x3 marker layout."""
    color = _CLR_REF if color is None else color
    L = board_length / 2.0
    lines = []
    for i in range(n + 1):
        t = -L + board_length * i / n
        lines.append(np.array([[t, -L, 0], [t, +L, 0]]))
        lines.append(np.array([[-L, t, 0], [+L, t, 0]]))
    for seg in lines:
        p = _project_board_pts(seg, T_aruco_in_cam, K)
        if p is None:
            return img
        cv2.line(img, tuple(p[0]), tuple(p[1]), (30, 30, 30), 4, cv2.LINE_AA)
        cv2.line(img, tuple(p[0]), tuple(p[1]), color, 2, cv2.LINE_AA)
    return img


def _draw_move_hint(img, T_ref, T_now, K, color):
    """Crosshair-to-crosshair offset glyph.

    Target = crosshair at the reference grid center. Detected = filled dot at
    the current board center, joined by a thin tether; aligned = dot sits
    inside the crosshair rings. ``color`` follows the alignment error (amber
    -> green). The numbers (and CLOSER/BACK, the depth the 2D tether can't
    show) are on the panel card."""
    c_ref = _project_board_pts(np.zeros((1, 3)), T_ref, K)
    c_now = _project_board_pts(np.zeros((1, 3)), T_now, K)
    if c_ref is None or c_now is None:
        return img
    p_now, p_ref = tuple(c_now[0]), tuple(c_ref[0])

    # Target crosshair: two rings + open cross (gap in the middle).
    for r_px, th in ((22, 2), (8, 2)):
        cv2.circle(img, p_ref, r_px, (30, 30, 30), th + 3, cv2.LINE_AA)
        cv2.circle(img, p_ref, r_px, _CLR_REF, th, cv2.LINE_AA)
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        a = (p_ref[0] + 12 * dx, p_ref[1] + 12 * dy)
        b = (p_ref[0] + 32 * dx, p_ref[1] + 32 * dy)
        cv2.line(img, a, b, (30, 30, 30), 5, cv2.LINE_AA)
        cv2.line(img, a, b, _CLR_REF, 2, cv2.LINE_AA)

    # Detected dot + tether.
    gap_px = float(np.hypot(p_ref[0] - p_now[0], p_ref[1] - p_now[1]))
    if gap_px > 14:
        cv2.line(img, p_ref, p_now, (30, 30, 30), 4, cv2.LINE_AA)
        cv2.line(img, p_ref, p_now, color, 2, cv2.LINE_AA)
    cv2.circle(img, p_now, 7, (30, 30, 30), -1, cv2.LINE_AA)
    cv2.circle(img, p_now, 5, color, -1, cv2.LINE_AA)

    return img


def _draw_detected_board(img, T_aruco_in_cam, board_length, K, color):
    """Detected board: thick outline + corner dots + translucent fill."""
    L = board_length / 2.0
    corners = np.array(
        [[-L, -L, 0], [+L, -L, 0], [+L, +L, 0], [-L, +L, 0]], dtype=np.float64
    )
    proj = _project_board_pts(corners, T_aruco_in_cam, K)
    if proj is None:
        return img
    overlay = img.copy()
    cv2.fillPoly(overlay, [proj.reshape(-1, 1, 2)], color)
    cv2.addWeighted(overlay, 0.25, img, 0.75, 0, img)
    cv2.polylines(img, [proj.reshape(-1, 1, 2)], True, (30, 30, 30), 8, cv2.LINE_AA)
    cv2.polylines(img, [proj.reshape(-1, 1, 2)], True, color, 5, cv2.LINE_AA)
    for p in proj:
        cv2.circle(img, tuple(p), 9, color, -1, cv2.LINE_AA)
    return img


def _draw_aruco_plane(img, T_aruco_in_cam, board_length, K, color=(0, 255, 255)):
    """Project the board's outline into the image and draw it."""
    L = board_length / 2.0
    corners = np.array(
        [[-L, -L, 0], [+L, -L, 0], [+L, +L, 0], [-L, +L, 0]], dtype=np.float64
    )
    pts_cam = (T_aruco_in_cam[:3, :3] @ corners.T + T_aruco_in_cam[:3, 3:4]).T
    if (pts_cam[:, 2] <= 1e-3).any():
        return img
    proj = (K @ (pts_cam / pts_cam[:, 2:3]).T).T[:, :2].astype(np.int32)
    cv2.polylines(img, [proj.reshape(-1, 1, 2)], True, color, 2, cv2.LINE_AA)
    return img


def _partition_corners(corners_all, ids_all):
    """Split a single ``cv2.aruco.detectMarkers`` result into per-arm
    ``(corners, ids, rejected)`` tuples consumable by ``do_est_aruco_pose``
    via its ``corners_est=`` kwarg.

    Returns ``(arm1_corners_est, arm2_corners_est)`` where each is either
    a ``(corners_subset, ids_subset, [])`` tuple or ``None`` if no marker
    from that arm's ID range was detected in this frame.

    Lifted verbatim (modulo this docstring) from
    exo_calibrate_bimanual.py — see the long rationale comment there.
    """
    if ids_all is None:
        return None, None
    ids_flat = ids_all.flatten()
    arm1_mask = np.array([int(i) in _ARM1_IDS for i in ids_flat])
    arm2_mask = np.array([int(i) in _ARM2_IDS for i in ids_flat])

    def _make(mask):
        if not mask.any():
            return None
        sub_corners = [corners_all[i] for i in np.where(mask)[0]]
        sub_ids = ids_all[mask].reshape(-1, 1)
        return (sub_corners, sub_ids, [])

    return _make(arm1_mask), _make(arm2_mask)


@dataclass
class _ArmSlot:
    """Per-arm slot inside the bimanual loop state.

    Each wrist calibration is genuinely independent (own camera, own
    history, own freeze joint state, own solve), so we keep ALL per-arm
    fields under this nested struct rather than naming them ``..._arm1``
    / ``..._arm2`` at the top level. The shared 3-press control flags
    (frozen / accumulate / status_text) live on the parent ``_LoopState``
    because every press affects both slots together.
    """

    arm_label: str  # "right" or "left"
    history: _PoseHistory  # PnP correspondences pool
    last_detection: Optional[dict] = None  # last successful per-frame detect
    # Populated by the daemon on every successful detect; the main thread
    # reads only at freeze time, so a plain assign is race-safe enough
    # (numpy 4x4 array assignment is atomic at the python-level).
    last_T_cam_aruco: Optional[np.ndarray] = None
    last_resid_px: float = float("nan")
    # Set by _solve_and_record after a successful yellow-#2 solve. Once
    # non-None, the capture loop draws the PREDICTED board outline
    # (live FK + this hand-eye) in GREEN on the wrist panel so the
    # operator can drive to a second view and verify immediately.
    T_ee_cam: Optional[np.ndarray] = None
    # Live follower handle for FK joint reads (attached after robot init).
    follower: Optional[object] = None


def _fk_base_to_ee(joint_state_7: np.ndarray) -> np.ndarray:
    """Compute ``T_base_ee`` from a YAM follower's 7-vector joint state.

    Lifted from wrist_calibrate.py — the kinematics object is cached at
    module level to amortise the mujoco model load. We share the SAME
    kinematics model for both arms because both YAM arms have identical
    morphology (the bimanual variant differs only in world placement,
    which is irrelevant to per-arm FK in the arm's OWN base frame).
    """
    from i2rt.robots.kinematics import Kinematics
    from raiden._xml_paths import get_yam_4310_linear_xml_path

    kin = globals().get("_KIN_CACHE")
    if kin is None:
        kin = Kinematics(get_yam_4310_linear_xml_path(), site_name="grasp_site")
        globals()["_KIN_CACHE"] = kin
    q = np.zeros(8, dtype=np.float64)
    q[:6] = joint_state_7[:6]
    return np.asarray(kin.fk(q), dtype=np.float64)


def _process_one_wrist(
    wrist_bgr,
    K_w,
    dist_w,
    arm_corners_est,
    aruco_board,
    board_length,
    state_accumulate: bool,
    slot: _ArmSlot,
):
    """Per-wrist per-frame: PnP solve + (optionally) pool the
    correspondences into the slot's history. Mirrors the single-arm
    capture loop's wrist block, factored into a helper so we don't
    duplicate it twice in the bimanual capture loop body.

    Returns the annotated BGR frame and a boolean ``wrist_seen``.
    """
    wrist_ann = wrist_bgr.copy()
    wrist_seen = False
    if arm_corners_est is None:
        return wrist_ann, wrist_seen

    try:
        rw = do_est_aruco_pose(
            wrist_bgr,
            ARUCO_DICT,
            aruco_board,
            board_length,
            cameraMatrix=K_w,
            distCoeffs=dist_w,
            corners_est=arm_corners_est,
        )
    except Exception:
        return wrist_ann, wrist_seen
    if rw == -1:
        return wrist_ann, wrist_seen

    wrist_ann = rw["pose_vis"]
    _draw_aruco_plane(wrist_ann, rw["est_aruco_pose"], board_length, K_w)
    wrist_seen = True

    # SAME center-shift undo as the single-arm version. ``do_est_aruco_pose``
    # returns a tvec that's been shifted to the board CENTER for rendering
    # convenience; the multi-frame pooled solver wants corner-origin
    # correspondences, so we shift back. See wrist_calibrate.py lines
    # 149-161 for the rationale (it's the same math).
    obj_cam, img_pts = rw["obj_img_pts"]
    rvec, tvec_pre = rw["rtvec"]
    R_mat = cv2.Rodrigues(rvec)[0]
    center_offset_board = np.array(
        [board_length / 2, board_length / 2, 0], dtype=np.float64
    )
    tvec_corner = tvec_pre - R_mat.dot(center_offset_board)
    obj_board = (R_mat.T @ (obj_cam.T - tvec_corner.reshape(3, 1))).T
    proj, _ = cv2.projectPoints(obj_cam.astype(np.float32), rvec, tvec_pre, K_w, dist_w)
    resid_px = float(
        np.linalg.norm(proj.reshape(-1, 2) - img_pts.reshape(-1, 2), axis=1).mean()
    )
    T_cam_aruco = rw["est_aruco_pose"]

    # Only accumulate during freeze #1 (parent state.accumulate). Same
    # rationale as the single-arm script: keeps the multi-frame pool
    # consistent with a single FK at solve time. Freeze #2's detections
    # are NOT pooled (it's a separate cross-validation snapshot, not
    # part of the calibration data).
    if state_accumulate:
        slot.history.add(
            obj_pts=obj_board.astype(np.float32),
            img_pts=img_pts.astype(np.float32),
            residual_px=resid_px,
            single_frame_t=T_cam_aruco[:3, 3],
        )
    slot.last_detection = {
        "T_cam_aruco": T_cam_aruco,
        "resid_px": resid_px,
        "n_markers": int(len(obj_cam) // 4),
    }
    slot.last_T_cam_aruco = T_cam_aruco
    slot.last_resid_px = resid_px
    return wrist_ann, wrist_seen


def _build_camera_record(
    arm: str,
    K: np.ndarray,
    dist: np.ndarray,
    T_ee_cam: np.ndarray,
    resolution: str,
    n_used: int,
    mean_resid_px: float,
    joint_state: List[float],
) -> dict:
    """Build ONE per-camera record matching the single-arm JSON schema
    (``_save_calibration_result`` in wrist_calibrate.py, lines 212–230).
    Kept in lockstep with that helper — if you add fields there, mirror
    them here.
    """
    return {
        "type": "wrist_one_shot",
        "method": "exo_board_pnp_at_known_joint_state",
        "arm": arm,
        "resolution": resolution,
        "intrinsics": {
            "camera_matrix": K.tolist(),
            "distortion_coeffs": [float(v) for v in np.asarray(dist).reshape(-1)[:5]],
            # image_size lets LiveVisualizer's point-cloud unprojection
            # scale K to the streamed resolution. Without it the default
            # (1280, 720) is used and points project to wrong locations.
            "image_size": (
                {
                    "HD720": [1280, 720],
                    "HD1080": [1920, 1080],
                    "HD2K": [2208, 1242],
                }.get(resolution, [1920, 1080])
            ),
        },
        "num_frames_used": int(n_used),
        "mean_reproj_residual_px": float(mean_resid_px),
        "capture_joint_state": [float(x) for x in joint_state],
        "extrinsics": {
            "success": True,
            "rotation_matrix": T_ee_cam[:3, :3].tolist(),
            "translation_vector": T_ee_cam[:3, 3].tolist(),
            "reference_frame": f"{arm}_grasp_site",
        },
    }


# ═══════════════════════════════════════════════════════════════════════════
# 4. Non-interactive capture-replay flow (from fidex_capture_replay.py)
# ═══════════════════════════════════════════════════════════════════════════

_HOME_7 = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float64)
_INTERMEDIATE_7 = np.array(
    [0.0097, 1.9213, 1.4582, -0.4324, 0.5880, -0.1459, 0.9923], dtype=np.float64
)


def _dump_capture(
    out: Path,
    cams: Dict[str, dict],
    scene_frames: Dict[str, List[np.ndarray]],
    wrist_caps: Dict[str, List[Tuple[np.ndarray, List[np.ndarray]]]],
    q_before_burst: Dict[str, List[np.ndarray]],
    meta: dict,
) -> None:
    """Save the capture for offline re-solving: lossless PNG frames per camera
    (scene/ego home burst, each wrist pose's burst) plus ``capture.json`` with each
    camera's solve-time K/dist and each wrist pose's joints before and after its burst. Frames are saved as the
    solve sees them: a camera with ``dist_raw`` set had its frames undistorted to K first."""
    out.mkdir(parents=True, exist_ok=True)

    def _arr(a):
        return None if a is None else np.asarray(a).tolist()

    info: dict = {**meta, "cameras": {}, "scene": {}, "wrist": {}}
    for role, h in cams.items():
        info["cameras"][role] = {
            "name": h["name"],
            "type": h.get("type", "zed"),
            "K": _arr(h["K"]),
            "dist": _arr(h["dist"]),
            # set when the saved frames were undistorted (to K) before saving: the camera's own coefficients
            "dist_raw": _arr(h.get("dist_raw")),
            "K_viz": _arr(h.get("K_viz")),
            "viz_size": _arr(h.get("viz_size")),
        }
    for role, frames in scene_frames.items():
        d = out / role
        d.mkdir(exist_ok=True)
        for i, f in enumerate(frames):
            cv2.imwrite(str(d / f"{i:03d}.png"), f)
        info["scene"][role] = {"dir": role, "n_frames": len(frames)}
    for arm, caps in wrist_caps.items():
        recs = []
        for pi, (q_after, frames) in enumerate(caps):
            d = out / f"wrist_{arm}" / f"pose_{pi}"
            d.mkdir(parents=True, exist_ok=True)
            for i, f in enumerate(frames):
                cv2.imwrite(str(d / f"{i:03d}.png"), f)
            qb = q_before_burst[arm][pi] if pi < len(q_before_burst[arm]) else None
            recs.append(
                {
                    "dir": str(d.relative_to(out)),
                    "n_frames": len(frames),
                    "q_before": _arr(qb),
                    "q_after": _arr(q_after),
                }
            )
        if recs:
            info["wrist"][arm] = recs
    (out / "capture.json").write_text(json.dumps(info, indent=2))
    n = sum(len(v) for v in scene_frames.values()) + sum(
        len(f) for caps in wrist_caps.values() for _, f in caps
    )
    print(f"  ✓ raw capture ({n} frames) saved -> {out}")


def _grab_burst(cam, n: int, warmup: int = 3) -> List[np.ndarray]:
    """Grab up to ``n`` BGR frames from one camera. Pure I/O — no detection.
    A few warmup grabs discard stale/rolling frames after a pose change."""
    for _ in range(warmup):
        _grab_bgr(cam)
        time.sleep(0.02)
    frames: List[np.ndarray] = []
    for _ in range(n):
        f = _grab_bgr(cam)
        if f is not None:
            frames.append(f)
        time.sleep(0.03)
    return frames


def _read_native_hd720_K(serial: int) -> Optional[Tuple[np.ndarray, list]]:
    """Open the ZED briefly AT HD720 to read its NATIVE HD720 left-cam K,
    then close. Necessary because the ZED resizer scales from the currently
    open resolution — querying Resolution(1280,720) from an HD1080 handle just
    does a (wrong) linear 720/1080 downscale (748 vs the true 549). The only
    way to get the true HD720 focal is to have the camera open at HD720.

    teleop streams depth at HD720, so this is the K the visualizer must use to
    unproject the depth map. Returns (K, [1280,720]) or None on failure."""
    import pyzed.sl as sl

    cam = sl.Camera()
    init = sl.InitParameters()
    init.set_from_serial_number(serial)
    init.camera_resolution = sl.RESOLUTION.HD720
    init.camera_fps = 30
    init.depth_mode = sl.DEPTH_MODE.NONE
    init.coordinate_units = sl.UNIT.METER
    try:
        if cam.open(init) != sl.ERROR_CODE.SUCCESS:
            return None
        cal = cam.get_camera_information().camera_configuration.calibration_parameters.left_cam
        K = np.array(
            [[cal.fx, 0, cal.cx], [0, cal.fy, cal.cy], [0, 0, 1]], dtype=np.float64
        )
        return K, [1280, 720]
    except Exception:
        return None
    finally:
        try:
            cam.close()
        except Exception:
            pass


def _wrist_multi_pose(
    E0: np.ndarray, caps, arm: str, K: np.ndarray, min_poses: int = 2
) -> Optional[dict]:
    """one hand-eye from several wrist poses: every pose's own-board sightings with that pose's joints (runtime frame,
    i2rt FK), solved together from ``E0``; scored leave-one-pose-out when there are three or more poses. None when
    fewer than ``min_poses`` poses see the board."""
    from raiden.calibration.wrist_multipose import (
        frame_observations,
        reprojection,
        solve_hand_eye,
    )

    def fk(q6):
        return _fk_base_to_ee(np.r_[np.asarray(q6, dtype=np.float64)[:6], 0.0])

    obs = [
        o
        for k, (qk, frames) in enumerate(caps)
        for bgr in frames
        for o in frame_observations(
            bgr, arm, K, np.eye(4), qk[:6], f"pose{k}", own_only=True
        )
    ]
    poses = sorted({o[4] for o in obs})
    if len(poses) < min_poses:
        return None
    E = solve_hand_eye(E0, obs, fk)
    held = []
    if len(poses) >= 3:
        for p in poses:
            train = [o for o in obs if o[4] != p]
            test = [o for o in obs if o[4] == p]
            held += list(reprojection(solve_hand_eye(E0, train, fk), test, fk))
    print(
        f"  [fidex] {arm} wrist: {len(obs)} board sightings over {len(poses)} poses solved together"
        + (f", {np.median(held):.1f} px held out by pose" if held else "")
    )
    return {
        "T_ee_cam": E,
        "sightings": len(obs),
        "poses": len(poses),
        "reproj_px": float(np.median(reprojection(E, obs, fk))),
        "held_out_px": float(np.median(held)) if held else None,
    }


def run_fidex_capture_replay(
    scene_cam_name: str,
    ego_cam_name: str,
    right_wrist_cam_name: str,
    left_wrist_cam_name: str,
    camera_config_file: str,
    scene_calibration_out: str,
    wrist_poses_file: str,
    resolution: str = "HD1080",
    n_frames: int = 20,
    top_k: int = 10,
    max_joint_vel_rad_s: float = 0.25,
    margin: float = 0.7,
    update_reference: bool = False,
    update_wrists: bool = False,
    arms: str = "bimanual",
    dump_dir: str = "",
) -> None:
    """Full calibration: scene/ego from a home burst, and -- only with ``update_wrists`` -- both wrist hand-eyes.

    The wrist mounts don't move between calibrations, and a rerun used to replace good hand-eyes with fresh single-pose
    solves; so by default the arms skip the wrist poses and the file's hand-eyes are kept. With ``update_wrists`` (after a
    wrist camera is remounted) each pose's frames are kept with THAT pose's joints: pose 0 gives a one-shot start and,
    with two or more poses, all poses' own-board sightings are solved together (``wrist_multipose``).
    """
    from raiden.robot.controller import RobotController, smooth_move_joints

    exo_arm1, exo_arm2 = load_bimanual_configs()

    # ── Which arm poses to visit for the WRIST capture. ─────────────────────
    wrist_poses = []
    _wp = Path(wrist_poses_file).expanduser()
    if _wp.exists():
        wrist_poses = json.loads(_wp.read_text()).get("poses", [])
    if update_wrists and not wrist_poses:
        raise RuntimeError(
            f"No wrist poses in {_wp}. Record one with "
            "`rd record_calibration_poses --target fidex` first."
        )

    # ── Open all cameras (name -> handle + intrinsics). ─────────────────────
    print("Opening cameras (scene, ego, both wrists)...")
    cams: Dict[str, dict] = {}
    for role, name in (
        ("scene", scene_cam_name),
        ("ego", ego_cam_name),
        ("wrist_r", right_wrist_cam_name),
        ("wrist_l", left_wrist_cam_name),
    ):
        try:
            cam_type, serial = _camera_from_config(camera_config_file, name)
            if cam_type == "realsense":
                if not role.startswith("wrist"):
                    raise RuntimeError(
                        "RealSense is supported for wrist cameras only (scene/ego need the ZED path)"
                    )
                # Viz intrinsics first (teleop's stream size), then the solve-size open; one handle at a time.
                _rv = _read_realsense_viz_K(serial)
                time.sleep(
                    1.0
                )  # let the device settle before the reopen, as for the ZED
                cam, K, dist, W, H = _open_realsense_native(serial)
                cams[role] = {
                    "name": name,
                    "type": cam_type,
                    "cam": cam,
                    "K": K,
                    "dist": dist,
                    "size": (W, H),
                    "K_viz": _rv[0] if _rv else None,
                    "viz_size": _rv[1] if _rv else None,
                    "dist_viz": _rv[2] if _rv else None,
                }
                _vtxt = (
                    f"viz K {_rv[1][0]}x{_rv[1][1]} fx={_rv[0][0, 0]:.1f}"
                    if _rv
                    else "viz K N/A"
                )
                print(f"  ✓ {role}: {name} (RealSense {serial}) {W}x{H} ({_vtxt})")
                continue
            if cam_type not in ("zed", "realsense"):
                # A camera the hardware backend provides (raiden-sim's): opened
                # through the Camera interface at its own size, with its own K;
                # its frames come rectified, and teleop streams the same size.
                cam, K, dist, W, H = _open_backend_camera(name, cam_type, serial)
                cams[role] = {
                    "name": name,
                    "type": cam_type,
                    "cam": cam,
                    "K": K,
                    "dist": dist,
                    "size": (W, H),
                    "K_viz": K,
                    "viz_size": [W, H],
                }
                print(f"  ✓ {role}: {name} ({cam_type} {serial}) {W}x{H}")
                continue
            serial = int(serial)
            # Depth/viz intrinsics FIRST, from a brief HD720 open (the true
            # native HD720 K, ~549 — not the 748 you get by linearly rescaling
            # the HD1080 K). teleop streams depth at HD720, so this is the K
            # the visualizer needs; the HD1080 K below is only for the marker
            # solve. Read before the HD1080 open so only one handle is live.
            # ALL cameras stream at HD720 in teleop, and the ZED's 720 focal
            # is NOT a linear rescale of the 1080 K (binned mode, wider FOV:
            # wrist 52.3 deg @720 vs 39.4 deg @1080) — wrist overlays render
            # 33% zoomed-in if the 1080 K is stored for viz.
            _viz = _read_native_hd720_K(serial)
            time.sleep(1.0)  # settle USB before reopening (ZED reopen race)
            cam, K, dist, W, H = _open_zed_native(serial, resolution)
            cams[role] = {
                "name": name,
                "type": "zed",
                "cam": cam,
                "K": K,
                "dist": dist,
                "size": (W, H),
                "K_viz": _viz[0] if _viz else None,
                "viz_size": _viz[1] if _viz else None,
            }
            _vtxt = f"viz K720 fx={_viz[0][0, 0]:.1f}" if _viz else "viz K720 N/A"
            print(f"  ✓ {role}: {name} (serial {serial}) {W}x{H} ({_vtxt})")
        except Exception as e:
            print(f"  ⚠ {role}: {name} failed to open ({e}); skipping")

    # ── Init FOLLOWERS ONLY, position control, no teleop/leaders/estop. ─────
    print("\nInitialising robot (followers only, no teleop)...")
    rc = RobotController(
        use_right_leader=False,
        use_left_leader=False,
        use_right_follower=(arms == "bimanual"),
        use_left_follower=True,
    )
    rc.check_can_interfaces()
    rc.initialize_robots(gravity_comp_mode=False)
    rc.move_to_home_positions(simultaneous=True)
    follower_r, follower_l = rc.follower_r, rc.follower_l

    # Raw frame bursts collected during motion; solved AFTER arms are home.
    scene_frames: Dict[str, List[np.ndarray]] = {}
    # per arm, per wrist pose: (achieved joints, that pose's frames). Pooling every pose's frames with the LAST pose's
    # joints (as before) mixes poses into one wrong board solve.
    wrist_caps: Dict[str, List[Tuple[np.ndarray, List[np.ndarray]]]] = {
        "right": [],
        "left": [],
    }
    # joints just before each wrist burst (the after-burst joints are in wrist_caps);
    # saved with ``dump_dir`` to spot an arm still settling while it is imaged.
    q_before_burst: Dict[str, List[np.ndarray]] = {"right": [], "left": []}
    if not update_wrists:
        print(
            "\n[capture] wrist hand-eyes kept from the file (pass --update-wrists after remounting a wrist camera)"
        )

    try:
        # ── (a) HOME burst: scene + ego see the base boards, arms clear. ────
        print("\n[capture] arms at home — grabbing scene/ego burst...")
        for role in ("scene", "ego"):
            if role in cams:
                scene_frames[role] = _grab_burst(cams[role]["cam"], n_frames)
                print(f"  grabbed {len(scene_frames[role])} frame(s) from {role}")

        # ── (b) WRIST-FOLD pose(s): grab both wrist cams. ───────────────────
        import threading

        for pi, pose in enumerate(wrist_poses if update_wrists else []):
            print(f"\n[capture] moving to wrist pose {pi + 1}/{len(wrist_poses)}...")
            # Move BOTH arms simultaneously (recorded together; symmetric
            # approach avoids one parked arm blocking the other's swing).
            ths = []
            for key, fol in (("follower_r", follower_r), ("follower_l", follower_l)):
                if fol is None or key not in pose:
                    continue
                tgt = np.array(pose[key], dtype=np.float64)
                delta = float(np.max(np.abs(tgt - np.asarray(fol.get_joint_pos()))))
                t_s = max(2.0, delta / max(max_joint_vel_rad_s, 1e-6))
                ths.append(
                    threading.Thread(
                        target=smooth_move_joints,
                        args=(fol, tgt),
                        kwargs=dict(time_interval_s=t_s, steps=200),
                        daemon=True,
                    )
                )
            for t in ths:
                t.start()
            for t in ths:
                t.join()

            print("[capture] holding — grabbing wrist burst...")
            for arm_label, key, fol in (
                ("right", "wrist_r", follower_r),
                ("left", "wrist_l", follower_l),
            ):
                if fol is not None and key in cams:
                    q_before_burst[arm_label].append(
                        np.asarray(fol.get_joint_pos(), dtype=np.float64)
                    )
                    frames = _grab_burst(cams[key]["cam"], n_frames)
                    wrist_caps[arm_label].append(
                        (np.asarray(fol.get_joint_pos(), dtype=np.float64), frames)
                    )

    finally:
        # ── (c) Home + release the motors BEFORE any solving. ───────────────
        print("\n[capture] returning home + releasing motors...")
        try:
            rc.shutdown()  # return_to_home() (gain-correct) -> close -> torque 0
        except Exception as e:
            print(f"  ⚠ shutdown warning: {e}")
        for role, h in cams.items():
            try:
                h["cam"].close()
            except Exception:
                pass

    _undistort_captures(cams, scene_frames, wrist_caps)

    if dump_dir:
        _dump_capture(
            Path(dump_dir).expanduser(),
            cams,
            scene_frames,
            wrist_caps,
            q_before_burst,
            dict(resolution=resolution, arms=arms, wrist_poses=wrist_poses),
        )

    # ══════════════════════════════════════════════════════════════════════
    # SOLVE PHASE — arms home, motors released. No motor contention possible.
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 64)
    print("  SOLVE PHASE (offline — arms home, motors released)")
    print("=" * 64)

    summary: List[Tuple[str, str, int, float]] = []  # (cam, arm, n_used, resid)

    # ── Scene/ego extrinsics from the home burst. ───────────────────────────
    link1 = exo_arm1.links["larger_coarse_board"]
    link2 = exo_arm2.links["larger_coarse_board_arm2"]
    board1 = exo_arm1.aruco_board_objects["larger_coarse_board"]
    board2 = exo_arm2.aruco_board_objects["larger_coarse_board_arm2"]
    blen1, blen2 = link1.board_length, link2.board_length
    T_a2l_1 = np.linalg.inv(link_to_aruco_transform(link1))
    T_a2l_2 = np.linalg.inv(link_to_aruco_transform(link2))

    cam_states: Dict[str, dict] = {}
    for role in ("scene", "ego"):
        if role not in cams or not scene_frames.get(role):
            continue
        h = cams[role]
        hist1, hist2 = BoardPoseHistory(60), BoardPoseHistory(60)
        for bgr in scene_frames[role]:
            a1, a2 = detect_and_split_boards(bgr)
            solve_arm_frame(
                bgr, a1, board1, blen1, T_a2l_1, h["K"], h["dist"], hist1, top_k
            )
            solve_arm_frame(
                bgr, a2, board2, blen2, T_a2l_2, h["K"], h["dist"], hist2, top_k
            )
        cam_states[h["name"]] = {
            "h1": hist1,
            "h2": hist2,
            "K": h["K"],
            "dist": h["dist"],
            "role": role,
        }

    scene_result, T_rb = solve_scene_extrinsics(
        cam_states, board1, board2, link1, link2, top_k
    )
    scene_handles: List[dict] = []
    for name, r in scene_result.items():
        role = cam_states[name]["role"]
        h = cams[role]
        scene_handles.append(
            {
                "name": name,
                "K": h["K"],
                "dist": h["dist"],
                "K_viz": h.get("K_viz"),
                "viz_size": h.get("viz_size"),
            }
        )
        if r["n_used_arm1"]:
            summary.append((name, "arm1", r["n_used_arm1"], r["multi_resid_arm1_px"]))
        if r["n_used_arm2"]:
            summary.append((name, "arm2", r["n_used_arm2"], r["multi_resid_arm2_px"]))

    if scene_result:
        save_bimanual_calibration_json(
            scene_result,
            scene_handles,
            resolution,
            Path(scene_calibration_out),
            T_right_in_left=T_rb,
            single_arm=(arms == "single"),
        )
        print(f"  ✓ scene/ego extrinsics -> {scene_calibration_out}")

    # ── Wrist hand-eyes from the fold burst + achieved joint states. ────────
    wrist_records: List[Tuple[str, dict]] = []
    for which, cam_key, board, blen, link, arm_label in (
        ("right", "wrist_r", board1, blen1, link1, "right"),
        ("left", "wrist_l", board2, blen2, link2, "left"),
    ):
        caps = wrist_caps[arm_label]
        q, frames = caps[0] if caps else (None, [])
        if cam_key not in cams or not frames or q is None:
            print(f"  ⚠ {arm_label} wrist: no frames/joint-state; skipping")
            continue
        h = cams[cam_key]
        hist = _PoseHistory(max_size=len(frames) + 2)
        slot = _ArmSlot(arm_label=arm_label, history=hist)

        for bgr in frames:
            try:
                gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                corners, ids, _ = cv2.aruco.detectMarkers(
                    gray, ARUCO_DICT, parameters=cv2.aruco.DetectorParameters()
                )
                a1, a2 = _partition_corners(corners, ids)
                est = a1 if arm_label == "right" else a2
            except Exception:
                est = None
            _process_one_wrist(
                bgr,
                h["K"],
                h["dist"],
                est,
                board,
                blen,
                state_accumulate=True,
                slot=slot,
            )

        obj_pool, img_pool, n_used, _ = hist.top_k_concatenated(top_k)
        if obj_pool is None or n_used == 0:
            print(f"  ✗ {arm_label} wrist: no detections pooled; skipping")
            continue
        T_cam_aruco, resid = _solve_multiframe_pose(
            obj_pool, img_pool, h["K"], h["dist"], blen
        )
        if T_cam_aruco is None:
            print(f"  ✗ {arm_label} wrist: solvePnP failed; skipping")
            continue
        from raiden.calibration.base_frame import LEGACY_TO_RUNTIME

        # board offsets are in the calibration model's base frame; _fk_base_to_ee
        # is i2rt FK (base origin 10 mm lower): bring the board into FK's frame
        T_base_aruco = LEGACY_TO_RUNTIME @ link_to_aruco_transform(link)
        T_base_ee = _fk_base_to_ee(q)
        T_ee_cam = np.linalg.inv(T_base_ee) @ T_base_aruco @ np.linalg.inv(T_cam_aruco)
        multi = (
            _wrist_multi_pose(T_ee_cam, caps, arm_label, h["K"])
            if len(caps) > 1
            else None
        )
        if multi is not None:
            T_ee_cam, n_used, resid = (
                multi["T_ee_cam"],
                multi["sightings"],
                multi["reproj_px"],
            )
        rec = _build_camera_record(
            arm=arm_label,
            K=h["K"],
            dist=h["dist"],
            T_ee_cam=T_ee_cam,
            resolution=resolution
            if h.get("type", "zed") == "zed"
            else "{}x{}".format(*h["size"]),
            n_used=n_used,
            mean_resid_px=resid,
            joint_state=list(q),
        )
        if multi is not None:
            rec["type"], rec["method"] = (
                "wrist_multi_pose",
                "multi_pose_board_reprojection",
            )
            rec["poses_used"] = multi["poses"]
            if multi.get("held_out_px") is not None:
                rec["held_out_reproj_px"] = multi["held_out_px"]
        # Store the ZED's native HD720 K for viz consumers — teleop streams
        # at HD720 and its focal is not a rescale of the solve-time 1080 K.
        # (A RealSense likewise: its stream-size K, and the stream's own distortion, since teleop's frames are raw.)
        if h.get("K_viz") is not None:
            rec["intrinsics"]["camera_matrix"] = np.asarray(h["K_viz"]).tolist()
            rec["intrinsics"]["image_size"] = list(h["viz_size"])
        if h.get("dist_viz") is not None:
            rec["intrinsics"]["distortion_coeffs"] = [
                float(v) for v in np.asarray(h["dist_viz"]).reshape(-1)[:5]
            ]
        wrist_records.append((h["name"], rec))
        summary.append((h["name"], arm_label, n_used, resid))

    if wrist_records:
        # Single-file design: write the wrist hand-eyes into the SAME file as
        # the scene/ego extrinsics (scene_calibration_out), in the
        # "hand_eye_calibration" form LiveVisualizer reads. So one --output-file
        # ends up with ALL four cameras — scene/ego (extrinsics) + both wrists
        # (hand_eye_calibration) — like the ChArUco runner's single file.
        from raiden.calibration.base_frame import RUNTIME, stamp, to_runtime

        out = Path(scene_calibration_out)
        cal = (
            to_runtime(json.loads(out.read_text())) if out.exists() else {"cameras": {}}
        )
        cal["base_frame"] = RUNTIME
        cal.setdefault("cameras", {})
        for cam_name, rec in wrist_records:
            viz_rec = {k: v for k, v in rec.items() if k != "extrinsics"}
            viz_rec["hand_eye_calibration"] = rec["extrinsics"]
            cal["cameras"][cam_name] = viz_rec
        stamp(cal)
        out.write_text(json.dumps(cal, indent=2))
        print(f"  ✓ wrist hand-eyes merged into {scene_calibration_out}")

    # ── Register in the metadata DB (same as the ChArUco runner) so
    # `rd record` links episodes to this calibration via
    # get_latest_calibration_result(). ──────────────────────────────────────
    if scene_result or wrist_records:
        try:
            from raiden.db.database import get_db

            _final = json.loads(Path(scene_calibration_out).expanduser().read_text())
            get_db().add_calibration_result(_final, str(scene_calibration_out))
            print("  ✓ calibration result recorded in DB")
        except Exception as _db_err:
            print(f"  ⚠ could not record calibration in DB: {_db_err}")

    # ── Camera-placement drift vs the blessed reference. ────────────────────
    if scene_result:
        from raiden._config import CALIBRATION_REFERENCE, rig_file, rig_file_for_write

        if update_reference:
            _ref_out = rig_file_for_write(CALIBRATION_REFERENCE)
            Path(_ref_out).write_text(
                Path(scene_calibration_out).expanduser().read_text()
            )
            print(f"  ✓ reference placement updated -> {_ref_out}")
        else:
            check_reference_divergence(
                scene_calibration_out, rig_file(CALIBRATION_REFERENCE)
            )

    # ── Detection summary (like original `rd calibrate`). ───────────────────
    print("\n" + "=" * 64)
    print("  DETECTION SUMMARY")
    print("=" * 64)
    if not summary:
        print("  ✗ nothing solved.")
    for cam, arm, n_used, resid in summary:
        flag = "✓" if resid < 2.0 else "⚠"
        print(f"  {flag} {cam:24s} {arm:5s}  {n_used:2d} frames  resid {resid:6.2f} px")
    print("=" * 64)
