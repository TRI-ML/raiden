"""The YAM base boards the fidex calibration solves against.

Each arm's base carries a v3 base board (``raiden.robot_models``, kind ``board``) with a 3x3 grid of 6x6 ArUco markers
on it: IDs 217-225 on the right arm's board (``RIGHT_BOARD``), 226-234 on the left arm's (``LEFT_BOARD``), so one
detection pass tells the arms apart. This module holds:

* the two marker grids (``board_grid``), with ``ARUCO_DICT`` and the board size, ``BOARD_LENGTH``;
* where each marker frame sits on its arm's base (``BoardMount``, ``link_to_aruco_transform``), in the calibration
  model's base frame (``raiden.calibration.base_frame.LEGACY``, 10 mm above i2rt's);
* ``load_bimanual_configs``, the right and left boards as the calibration uses them;
* ``do_est_aruco_pose``, one board's pose from one image.

The left board's mount is mirrored across the base's x axis on the YAM stations (``"mirrored"``, the default). An
unmirrored left mount is ``"standard"``.

Vendored from exo_redo (``ExoConfigs/{exoskeleton,panda_exo,yam_exo}.py`` and ``exo_utils.do_est_aruco_pose``),
cut down to the YAM boards. Every number and operation is unchanged, so the calibration results are too.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
from cv2 import aruco
from scipy.spatial.transform import Rotation as R

ARUCO_DICT = aruco.getPredefinedDictionary(aruco.DICT_6X6_250)

RIGHT_BOARD = "larger_coarse_board"  # arm 1, IDs 217-225
LEFT_BOARD = "larger_coarse_board_arm2"  # arm 2, IDs 226-234
BOARD_IDS = {RIGHT_BOARD: range(217, 217 + 9), LEFT_BOARD: range(226, 226 + 9)}

# exo_redo's sizes: its 6x6 board's markers, 9.5 cm across with a tenth of a marker between them; the 3x3 board has
# markers twice that size. Written as exo_redo computes them, so the floats are bit-identical.
_n_fine = 6
_x_fine = (4.75 * 2) / ((_n_fine + (_n_fine - 1) / 10) * 100)
_n = 3
MARKER_LENGTH = 2 * _x_fine
BOARD_LENGTH = _n * MARKER_LENGTH + (_n - 1) * (MARKER_LENGTH / 10)  # 93.54 mm


def board_grid(name: str) -> "aruco.GridBoard":
    """The ArUco grid printed on board ``name`` (``RIGHT_BOARD`` or ``LEFT_BOARD``)."""
    first = BOARD_IDS[name].start
    return aruco.GridBoard(
        size=(_n, _n),
        markerLength=MARKER_LENGTH,
        markerSeparation=MARKER_LENGTH / 10,
        dictionary=ARUCO_DICT,
        ids=np.arange(first, first + _n * _n, dtype=np.int32).reshape(-1, 1),
    )


@dataclass
class BoardMount:
    """Where a board's marker frame sits on its arm's base body."""

    mujoco_name: str  # the base body
    aruco_offset_pos: np.ndarray  # [x, y, z] mm, from the base to the marker frame
    aruco_offset_rot: np.ndarray  # [rx, ry, rz] euler xyz, radians
    aruco_board_name: str
    board_length: float  # m
    # The base mesh's pose on the base body; with offsets_in_robot_mesh_frame the offsets are in that mesh's frame.
    robot_mesh_pos: Optional[np.ndarray] = None  # m
    robot_mesh_quat: Optional[np.ndarray] = None  # wxyz
    offsets_in_robot_mesh_frame: bool = False
    mount: str = "standard"  # or "mirrored" (see mirror_board_mount)


def _robot_mesh_frame(cfg: BoardMount):
    mesh_pos = (
        np.zeros(3) if cfg.robot_mesh_pos is None else np.asarray(cfg.robot_mesh_pos)
    )
    mesh_quat_wxyz = (
        np.array([1.0, 0.0, 0.0, 0.0])
        if cfg.robot_mesh_quat is None
        else np.asarray(cfg.robot_mesh_quat)
    )
    mesh_rot = R.from_quat(mesh_quat_wxyz[[1, 2, 3, 0]])
    return mesh_pos, mesh_quat_wxyz, mesh_rot


def _child_pose_in_link_frame(
    cfg: BoardMount,
    offset_pos_mm: np.ndarray,
    offset_rot: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Child pos (m) and quat (wxyz) in the base body's frame."""
    offset_rot = np.zeros(3) if offset_rot is None else np.asarray(offset_rot)
    if cfg.offsets_in_robot_mesh_frame:
        mesh_pos, _, mesh_rot = _robot_mesh_frame(cfg)
        pos = mesh_pos + mesh_rot.apply(offset_pos_mm / 1000)
        rot = mesh_rot * R.from_euler("xyz", offset_rot)
    else:
        pos = offset_pos_mm / 1000
        rot = R.from_euler("xyz", offset_rot)
    return pos, rot.as_quat()[[3, 0, 1, 2]]


def link_to_aruco_transform(cfg: BoardMount) -> np.ndarray:
    """4x4 transform from the base body's frame to the board's ArUco frame."""
    pos, quat_wxyz = _child_pose_in_link_frame(
        cfg, cfg.aruco_offset_pos, cfg.aruco_offset_rot
    )
    T = np.eye(4)
    T[:3, :3] = R.from_quat(quat_wxyz[[1, 2, 3, 0]]).as_matrix()
    T[:3, 3] = pos
    return T


class BoardConfig:
    """One arm's board as the calibration uses it: ``links[name]`` is its mount, ``aruco_board_objects[name]`` its
    marker grid."""

    def __init__(self, name: str, mount: BoardMount):
        self.name = name
        self.links: Dict[str, BoardMount] = {mount.aruco_board_name: mount}
        self.aruco_board_objects: Dict[str, "aruco.GridBoard"] = {
            mount.aruco_board_name: board_grid(mount.aruco_board_name)
        }


def _yam_base_mount(board: str, x_mm: float) -> BoardMount:
    # The YAM's base body is "arm"; its base mesh sits on it as in the calibration model's yam.xml
    # (<geom pos="0 0 -0.0006" quat="1 0 0 1" mesh="model2"/>), and the offsets are in that mesh's frame.
    return BoardMount(
        mujoco_name="arm",
        # The v3 boards (2026-09-01 CAD) sit on two locating pins in the base plate's round hole and slot, their front
        # edge flush with the plate's (confirmed on the stations, 2026-11-17): the marker centre is 4.6 mm further
        # along mesh +y than v2's [175.23, -19.6, -4.1] (and 0.3 mm in x), measured from the v3 board and base
        # meshes' pin and hole axes (raiden-sim 134b8ee).
        aruco_offset_pos=np.array([x_mm, -15.0, -4.1]),
        aruco_offset_rot=np.array([0.0, 0.0, 0.0]),
        aruco_board_name=board,
        board_length=BOARD_LENGTH,
        robot_mesh_pos=np.array([0.0, 0.0, -0.0006]),
        robot_mesh_quat=np.array([0.70710678, 0.0, 0.0, 0.70710678]),
        offsets_in_robot_mesh_frame=True,
    )


def right_board_config() -> BoardConfig:
    """The right arm's board (arm 1)."""
    return BoardConfig("YAM_BaseOnly", _yam_base_mount(RIGHT_BOARD, 175.53))


def left_board_config() -> BoardConfig:
    """The left arm's board (arm 2) on a standard mount; see ``mirror_board_mount``."""
    return BoardConfig("YAM_BaseOnly_Arm2", _yam_base_mount(LEFT_BOARD, 175.43))


BOARD_MOUNTS = ("mirrored", "standard")
DEFAULT_LEFT_BOARD_MOUNT = "mirrored"


def mirror_board_mount(config: BoardConfig, *, verbose: bool = True) -> None:
    """Mirror a board's mount across the base's x axis, in place (idempotent).

    The YAM stations' left (arm-2) boards are mounted mirrored across x (for clearance): only the mirrored offset fits
    their images (station check, 2026-11-08). So the marker's x offset changes sign.
    """
    for link_cfg in config.links.values():
        if link_cfg.mount == "mirrored":
            continue
        link_cfg.mount = "mirrored"
        old = np.asarray(link_cfg.aruco_offset_pos, dtype=np.float64).copy()
        link_cfg.aruco_offset_pos = np.array(
            [-old[0], old[1], old[2]], dtype=np.float64
        )
        if verbose:
            print(
                f"  [fidex] {link_cfg.aruco_board_name}: mirrored mount, "
                f"aruco_offset_pos.x {old[0]:+.2f} → {-old[0]:+.2f}"
            )


def load_bimanual_configs(
    left_board_mount: str = DEFAULT_LEFT_BOARD_MOUNT, *, verbose: bool = True
) -> Tuple[BoardConfig, BoardConfig]:
    """The (right, left) arms' boards (arm 1, arm 2), fresh copies.

    Args:
        left_board_mount: ``"mirrored"`` (the YAM stations') or ``"standard"``.
        verbose: print the mirroring.
    """
    if left_board_mount not in BOARD_MOUNTS:
        raise ValueError(
            f"left_board_mount must be one of {BOARD_MOUNTS}, got {left_board_mount!r}"
        )
    right, left = right_board_config(), left_board_config()
    if left_board_mount == "mirrored":
        mirror_board_mount(left, verbose=verbose)
    return right, left


def do_est_aruco_pose(
    frame,
    aruco_dict,
    board,
    board_length,
    cameraMatrix=None,
    distCoeffs=None,
    pose_vis=None,
    corners_est=None,
    corners_vis=None,
):
    """One board's pose in the camera from one image.

    Detects the markers (or takes ``corners_est``, a ``(corners, ids, rejected)`` detection), solves the board pose
    with IPPE, keeps the solution whose board faces the camera, and returns its ArUco-frame pose (centred on the
    board, y and z flipped) as ``est_aruco_pose``, with the PnP inputs, ``rtvec`` (the board-centre tvec) and the
    annotated image (``pose_vis``). Returns -1 when no marker is found. Without ``cameraMatrix`` it estimates a focal
    length from the markers.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.uint8)
    if corners_est is None:
        corners, ids, rejected = cv2.aruco.detectMarkers(
            gray, aruco_dict, parameters=aruco.DetectorParameters()
        )
    else:
        corners, ids, rejected = corners_est
    if ids is None:
        return -1

    corners_vis = cv2.aruco.drawDetectedMarkers(
        cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR) if corners_vis is None else corners_vis,
        corners,
        ids,
    )
    W, H = frame.shape[:2][::-1]
    f0 = max(W, H) // 2
    dist_given = distCoeffs is not None
    if not dist_given:
        distCoeffs = np.zeros((8, 1), dtype=np.float64)
    if cameraMatrix is None:
        if dist_given:  # exo_redo's version failed here too (an unbound name)
            raise ValueError("estimating the camera matrix needs distCoeffs=None")
        camera_matrix_init = np.array(
            [[f0, 0, W / 2.0], [0, f0, H / 2.0], [0, 0, 1.0]], dtype=np.float64
        )
        flags = (
            cv2.CALIB_ZERO_TANGENT_DIST
            | cv2.CALIB_FIX_K1
            | cv2.CALIB_FIX_K2
            | cv2.CALIB_FIX_K3
            | cv2.CALIB_FIX_K4
            | cv2.CALIB_FIX_K5
            | cv2.CALIB_FIX_K6
            | cv2.CALIB_FIX_ASPECT_RATIO
            | cv2.CALIB_FIX_PRINCIPAL_POINT
        )
        _, cameraMatrix, distCoeffs, _, _ = aruco.calibrateCameraAruco(
            corners,
            ids,
            np.array([len(ids)]),
            board,
            gray.shape[::-1],
            camera_matrix_init,
            distCoeffs,
            flags=flags,
        )

    # solvePnPGeneric returns every solution, to resolve the pose ambiguity.
    obj_pts, img_pts = cv2.aruco.getBoardObjectAndImagePoints(board, corners, ids)
    if obj_pts is None or obj_pts.size == 0:
        return -1
    obj_pts = obj_pts.reshape(-1, 3).astype(np.float32)
    img_pts = img_pts.reshape(-1, 2).astype(np.float32)

    _, rvecs, tvecs, _ = cv2.solvePnPGeneric(
        obj_pts, img_pts, cameraMatrix, distCoeffs, flags=cv2.SOLVEPNP_IPPE
    )

    # The pose whose board normal points toward the camera.
    best_idx = 0
    for i, (rv, tv) in enumerate(zip(rvecs, tvecs)):
        R_mat, _ = cv2.Rodrigues(rv)
        normal = R_mat @ np.array([0.0, 0.0, 1.0])  # board +Z in camera coords
        board_in_front = tv[2] > 0  # Z must be positive
        faces_camera = normal[2] < 0  # normal points toward camera
        if board_in_front and faces_camera:
            best_idx = i
            break
    rvec, tvec = rvecs[best_idx][:, 0], tvecs[best_idx][:, 0]

    # Object points in the camera frame, for the callers' residuals.
    obj_pts_cam = (cv2.Rodrigues(rvec)[0] @ obj_pts.T + tvec.reshape(3, 1)).T

    R_mat = cv2.Rodrigues(rvec)[0]
    center_offset_board = np.array(
        [board_length / 2, board_length / 2, 0], dtype=np.float64
    )
    tvec = tvec + R_mat.dot(center_offset_board)

    # Axes at a fixed 30 mm.
    pose_vis = cv2.drawFrameAxes(
        corners_vis, cameraMatrix, np.zeros((1, 5)), rvec, tvec, 0.03
    )

    est_aruco_pose = np.eye(4)
    est_aruco_pose[:3, 3] = tvec
    est_aruco_pose[:3, :3] = R_mat
    est_aruco_pose[:, 1:-1] *= -1

    return {
        "est_aruco_pose": est_aruco_pose,
        "pose_vis": pose_vis,
        "corners_vis": corners_vis,
        "corners": (ids.flatten(), corners),
        "cameraMatrix": cameraMatrix,
        "rtvec": (rvec, tvec),
        "distCoeffs": distCoeffs,
        "corners_est": (corners, ids, rejected),
        "obj_img_pts": (obj_pts_cam, img_pts),
    }
