"""Multi-pose wrist hand-eye from the base boards the wrist cameras see during ordinary recordings.

The fidex one-shot (``exo_board_pnp_at_known_joint_state``) solves ``grasp_site <- camera`` from ONE arm pose, so
FK error at that pose and PnP depth error both land in the hand-eye. Against board sightings at other poses the
one-shot hand-eyes on taro / yukon / russet reproject the board corners 7-31 px off (median) and sit 1.4-4 deg off
(2026-11-08). This module pools every frame of every given recording in which a base board is visible, takes the
board corners into the arm's base frame (``boards`` offsets, arm-2 mirror, bimanual transform for the other arm's board,
runtime base frame), and solves the one hand-eye that minimises corner reprojection over all of them with i2rt FK at
each frame's measured joints. ``--loro`` scores it leave-one-recording-out (held-out reprojection), which is the number
to trust; taro/russet went from 12-31 px to 3.7-9.1 px held out.

  python -m raiden.calibration.wrist_multipose --arm left ~/data/raw/<Task>/<NNNN> ... [--loro] [--write FILE]

Read-only on the recordings; ``--write`` updates that camera's ``hand_eye_calibration`` in FILE (runtime frame).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot

from raiden.calibration.base_frame import (
    LEGACY_TO_RUNTIME,
    RUNTIME,
    right_in_left,
    stamp,
    to_runtime,
)

Obs = Tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, str
]  # (q6, X_base (N,3) runtime frame, img (N,2), K, recording)


def _exp(x):
    T = np.eye(4)
    T[:3, :3] = Rot.from_rotvec(x[:3]).as_matrix()
    T[:3, 3] = x[3:]
    return T


def reprojection(E: np.ndarray, obs: List[Obs], fk: Callable) -> np.ndarray:
    """per-observation mean corner reprojection (px) of camera = FK(q) @ E"""
    out = []
    for q, X, img, K, _ in obs:
        Tcb = np.linalg.inv(fk(q) @ E)
        c = X @ Tcb[:3, :3].T + Tcb[:3, 3]
        px = np.c_[
            K[0, 0] * c[:, 0] / c[:, 2] + K[0, 2], K[1, 1] * c[:, 1] / c[:, 2] + K[1, 2]
        ]
        out.append(float(np.linalg.norm(px - img, axis=1).mean()))
    return np.asarray(out)


def solve_hand_eye(E0: np.ndarray, obs: List[Obs], fk: Callable) -> np.ndarray:
    """hand-eye (grasp_site <- camera) minimising corner reprojection over all observations (soft-L1, 2 px)"""

    def resid(x):
        E = _exp(x) @ E0
        r = []
        for q, X, img, K, _ in obs:
            Tcb = np.linalg.inv(fk(q) @ E)
            c = X @ Tcb[:3, :3].T + Tcb[:3, 3]
            r.append(
                (
                    np.c_[
                        K[0, 0] * c[:, 0] / c[:, 2] + K[0, 2],
                        K[1, 1] * c[:, 1] / c[:, 2] + K[1, 2],
                    ]
                    - img
                ).ravel()
            )
        return np.concatenate(r)

    sol = least_squares(
        resid,
        np.zeros(6),
        loss="soft_l1",
        f_scale=2.0,
        x_scale=np.r_[np.full(3, 0.005), np.full(3, 0.003)],
    )
    return _exp(sol.x) @ E0


def frame_observations(
    bgr: np.ndarray,
    arm: str,
    K: np.ndarray,
    T_rl: np.ndarray,
    q6,
    tag: str,
    min_markers: int = 4,
    own_only: bool = False,
) -> List[Obs]:
    """board sightings in one wrist frame: each board's detected corners lifted into the arm's own base (runtime frame;
    the other arm's board through ``T_rl``, right base in left base), with the frame's joints. ``own_only`` keeps only
    the arm's own board, so the result does not depend on the bimanual transform."""
    from raiden.calibration.boards import link_to_aruco_transform, load_bimanual_configs
    from raiden.calibration.fidex import detect_and_split_boards

    exo1, exo2 = load_bimanual_configs(verbose=False)
    boards = {
        "right": (exo1, "larger_coarse_board"),
        "left": (exo2, "larger_coarse_board_arm2"),
    }
    a1, a2 = detect_and_split_boards(bgr)
    obs: List[Obs] = []
    for bside, est in (("right", a1), ("left", a2)):
        if est is None or len(est[1]) < min_markers or (own_only and bside != arm):
            continue
        exo, lname = boards[bside]
        link, board = exo.links[lname], exo.aruco_board_objects[lname]
        obj, imgp = cv2.aruco.getBoardObjectAndImagePoints(board, est[0], est[1])
        obj = obj.reshape(-1, 3).astype(np.float64)
        imgp = imgp.reshape(-1, 2).astype(np.float64)
        ok, rv, tv = cv2.solvePnP(obj, imgp, K, None, flags=cv2.SOLVEPNP_IPPE)
        if (
            not ok
            or np.linalg.norm(
                cv2.projectPoints(obj, rv, tv, K, None)[0].reshape(-1, 2) - imgp, axis=1
            ).mean()
            > 2.0
        ):
            continue
        # board raw corners -> that arm's base (inverse of do_est_aruco_pose's post-processing), then own base
        L2A = link_to_aruco_transform(link)
        e = L2A.copy()
        e[:, 1:-1] *= -1
        Rr = e[:3, :3]
        tr = e[:3, 3] - Rr @ np.array([link.board_length / 2, link.board_length / 2, 0])
        X = LEGACY_TO_RUNTIME[:3, :3] @ (obj @ Rr.T + tr).T
        X = X.T + LEGACY_TO_RUNTIME[:3, 3]
        if bside != arm:
            T = T_rl if bside == "right" else np.linalg.inv(T_rl)
            X = X @ T[:3, :3].T + T[:3, 3]
        obs.append((np.asarray(q6, dtype=np.float64)[:6], X, imgp, K, tag))
    return obs


def observations_from_recording(
    rec: Path, arm: str, step: int = 3, min_markers: int = 4
) -> List[Obs]:
    """board sightings in one recording's wrist video (pyzed; read-only)"""
    import pyzed.sl as sl

    cal = to_runtime(json.loads((rec / "calibration_results.json").read_text()))
    cam_name = f"{arm}_wrist_camera"
    K = np.asarray(
        cal["cameras"][cam_name]["intrinsics"]["camera_matrix"], dtype=np.float64
    )
    T_rl = right_in_left(cal, RUNTIME)
    rd = np.load(rec / "robot_data.npz", allow_pickle=True)
    ts = rd["timestamps"].astype(np.float64)
    qkey = f"follower_{arm[0]}_joint_pos"
    init = sl.InitParameters()
    init.set_from_svo_file(str(rec / "cameras" / f"{cam_name}.svo2"))
    init.svo_real_time_mode = False
    init.depth_mode = sl.DEPTH_MODE.NONE
    cam = sl.Camera()
    if cam.open(init) != sl.ERROR_CODE.SUCCESS:
        return []
    img = sl.Mat()
    obs: List[Obs] = []
    k = 0
    while cam.grab() == sl.ERROR_CODE.SUCCESS:
        k += 1
        if k % step:
            continue
        cam.retrieve_image(img, sl.VIEW.LEFT)
        t = cam.get_timestamp(sl.TIME_REFERENCE.IMAGE).get_nanoseconds()
        q = rd[qkey][int(np.argmin(np.abs(ts - t)))][:6]
        obs += frame_observations(
            img.get_data()[:, :, :3].copy(), arm, K, T_rl, q, str(rec), min_markers
        )
    cam.close()
    return obs


def main(argv: Optional[List[str]] = None) -> None:
    from raiden.calibration.base_frame import _default_fk

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("recordings", nargs="+", type=Path)
    ap.add_argument("--arm", choices=("left", "right"), required=True)
    ap.add_argument("--step", type=int, default=3)
    ap.add_argument("--loro", action="store_true", help="leave-one-recording-out score")
    ap.add_argument(
        "--write", type=Path, help="calibration_results.json to update (runtime frame)"
    )
    a = ap.parse_args(argv)
    fk = _default_fk()
    obs = [
        o for r in a.recordings for o in observations_from_recording(r, a.arm, a.step)
    ]
    if len(obs) < 10:
        raise SystemExit(
            f"only {len(obs)} board sightings; record a few poses with the wrist camera on a base board"
        )
    cal0 = to_runtime(
        json.loads((a.recordings[0] / "calibration_results.json").read_text())
    )
    he = cal0["cameras"][f"{a.arm}_wrist_camera"]["hand_eye_calibration"]
    E0 = np.eye(4)
    E0[:3, :3] = np.asarray(he["rotation_matrix"])
    E0[:3, 3] = np.ravel(he["translation_vector"])
    from raiden.calibration.joint_offsets import hand_eye_joint_offsets, offset_joints

    # the stored hand-eye is scored as it is used: FK(q + dq) @ E0 when it carries joint offsets
    dq0 = hand_eye_joint_offsets(he, f"{a.arm}_wrist_camera")

    def fk0(q):
        return fk(offset_joints(q, dq0))

    print(
        f"{len(obs)} sightings from {len({o[4] for o in obs})} recordings; stored hand-eye"
        f"{' (with its joint offsets)' if dq0 is not None else ''}: {np.median(reprojection(E0, obs, fk0)):.1f} px"
    )
    E = solve_hand_eye(E0, obs, fk)
    print(
        f"multi-pose hand-eye: {np.median(reprojection(E, obs, fk)):.1f} px in sample; moved "
        f"{np.linalg.norm(E[:3, 3] - E0[:3, 3]) * 1000:.1f} mm, "
        f"{np.degrees(np.linalg.norm(Rot.from_matrix(E[:3, :3] @ E0[:3, :3].T).as_rotvec())):.2f} deg"
    )
    loro = None
    if a.loro:
        held = []
        for rec in sorted({o[4] for o in obs}):
            train = [o for o in obs if o[4] != rec]
            test = [o for o in obs if o[4] == rec]
            if len(train) >= 10:
                held += list(reprojection(solve_hand_eye(E0, train, fk), test, fk))
        loro = float(np.median(held)) if held else None
        print(
            f"leave-one-recording-out: {loro:.1f} px"
            if loro is not None
            else "leave-one-recording-out: needs >= 2 recordings"
        )
    if a.write:
        cal = to_runtime(json.loads(a.write.read_text()))
        c = cal["cameras"][f"{a.arm}_wrist_camera"]
        if "joint_offsets_rad" in (c.get("hand_eye_calibration") or {}):
            print(
                "note: the file's joint offsets go with its old hand-eye; this fit has none"
            )
        c["hand_eye_calibration"] = {  # replaced whole: no joint offsets (FK(q) @ E)
            "success": True,
            "rotation_matrix": E[:3, :3].tolist(),
            "translation_vector": E[:3, 3].tolist(),
            "reference_frame": f"{a.arm}_grasp_site",
        }
        c["method"] = "multi_pose_board_reprojection"
        c["num_frames_used"] = len(obs)
        c["recordings_used"] = sorted({o[4] for o in obs})
        c["mean_reproj_residual_px"] = float(np.median(reprojection(E, obs, fk)))
        if loro is not None:
            c["held_out_reproj_px"] = loro
        cal["base_frame"] = RUNTIME
        stamp(cal)
        a.write.write_text(json.dumps(cal, indent=2))
        print(f"wrote {a.write}")


if __name__ == "__main__":
    main()
