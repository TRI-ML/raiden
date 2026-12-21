"""Tool-agnostic Rerun helpers shared by the visualizers.

Kept separate from :mod:`raiden.visualizer` so the lightweight pieces
(``start_web_viewer``) can be imported by the robot stack — teleop, replay,
server, calibration — without pulling in the full visualization tools.

Contents:

* :func:`start_web_viewer` — start a Rerun gRPC + web viewer and print the
  SSH-tunnel hint.  One home for the memory limit and PATH fixup.
* :class:`RobotMeshLogger` — load the MuJoCo robot model and log its meshes,
  driven by joint positions via FK.
* :func:`viz_depth` / :func:`reconstruct_points` — depth colorization and
  pixel unprojection used by the offline visualizer.
* ``JOINT_COLORS`` / ``BODY_JOINT_MAP`` — per-joint colors and the MuJoCo body
  → joint-index map used for mesh coloring and time-series plots.
"""

import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from urllib.parse import quote

import cv2
import mujoco
import numpy as np

from raiden import robot_models


def _get_robot_xml(gripper: Optional[str] = None) -> str:
    """The robot the viewers draw: the YAM arm with ``gripper``, or the station's (rig_config/gripper.json; Fin-Ray by
    default)."""
    from raiden._xml_paths import get_yam_viz_xml_path

    return get_yam_viz_xml_path(gripper=gripper)


# Per-joint colors shared between the time series plots and 3D mesh links.
# Index 0=joint1 (base) through 5=joint6 (wrist), 6=gripper.
JOINT_COLORS = [
    [170, 60, 60],  # j1 - red
    [60, 140, 60],  # j2 - green
    [60, 90, 170],  # j3 - blue
    [170, 130, 40],  # j4 - yellow
    [130, 60, 160],  # j5 - purple
    [60, 150, 150],  # j6 - cyan
    [120, 120, 120],  # gripper - grey
]

# Map MuJoCo body name -> joint index for mesh coloring
BODY_JOINT_MAP = {
    "world": -1,
    "arm": -1,
    "link1": 0,
    "link_1": 0,
    "link2": 1,
    "link_2": 1,
    "link3": 2,
    "link_3": 2,
    "link4": 3,
    "link_4": 3,
    "link5": 4,
    "link_5": 4,
    "link_6": 5,
    "tip_left": 6,
    "link_left_finger": 6,
    "tip_right": 6,
    "link_right_finger": 6,
}


def _ensure_rerun_on_path() -> None:
    """Prepend the venv bin/ to PATH so rerun-sdk can find its viewer binary.

    When raiden is installed as a uv tool, the venv's bin/ is not on PATH, so
    ``shutil.which("rerun")`` fails.  The current Python executable lives in the
    same bin/ where pip/uv installs the ``rerun`` binary.
    """
    venv_bin = str(Path(sys.executable).parent)
    if venv_bin not in os.environ.get("PATH", ""):
        os.environ["PATH"] = venv_bin + os.pathsep + os.environ.get("PATH", "")


def start_web_viewer(
    app_id: str,
    *,
    web_port: int = 9877,
    grpc_port: Optional[int] = None,
    memory_limit: Optional[str] = None,
    quiet: bool = False,
) -> Tuple[str, str]:
    """Init Rerun and serve a gRPC + web viewer; return ``(server_uri, url)``.

    Args:
        app_id: Rerun application id passed to ``rr.init``.
        web_port: HTTP port for the web viewer.
        grpc_port: gRPC port; defaults to ``web_port + 1``.
        memory_limit: ``server_memory_limit`` for the gRPC store (e.g.
            ``"256MiB"``).  Bounds retained rows so a live stream logged to an
            advancing timeline does not grow without bound.  None = default.
        quiet: Suppress the viewer-URL / SSH-tunnel print.
    """
    import rerun as rr

    _ensure_rerun_on_path()
    if grpc_port is None:
        grpc_port = web_port + 1

    rr.init(app_id)
    kwargs: dict = {}
    if memory_limit is not None:
        kwargs["server_memory_limit"] = memory_limit
    server_uri = rr.serve_grpc(grpc_port=grpc_port, **kwargs)
    rr.serve_web_viewer(web_port=web_port, open_browser=False)

    url = f"http://localhost:{web_port}?url={quote(server_uri, safe='')}"
    if not quiet:
        print(f"\nRerun viewer: {url}")
        print(
            f"SSH tunnel:   ssh -L {web_port}:localhost:{web_port}"
            f" -L {grpc_port}:localhost:{grpc_port} <host>\n"
        )
    return server_uri, url


def apply_joint_pos(
    model: "mujoco.MjModel", data: "mujoco.MjData", joint_pos: np.ndarray
) -> None:
    """Write ``joint_pos`` into ``data.qpos`` (denormalizing slide joints and
    enforcing coupled-finger equality constraints) and run ``mj_forward``."""
    n = min(len(joint_pos), model.nq)
    data.qpos[:n] = joint_pos[:n]
    # Denormalize slide joints (gripper: [0,1] -> physical metres)
    for j in range(model.njnt):
        adr = model.jnt_qposadr[j]
        if adr >= n:
            continue
        if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_SLIDE:
            lo, hi = model.jnt_range[j]
            data.qpos[adr] = lo + data.qpos[adr] * (hi - lo)
    # Enforce equality constraints (coupled fingers)
    for i in range(model.neq):
        if model.eq_type[i] != mujoco.mjtEq.mjEQ_JOINT:
            continue
        adr1 = model.jnt_qposadr[model.eq_obj1id[i]]
        adr2 = model.jnt_qposadr[model.eq_obj2id[i]]
        coef = model.eq_data[i, :5]
        data.qpos[adr2] = np.polyval(coef[::-1], data.qpos[adr1])
    mujoco.mj_forward(model, data)


class BimanualContourRenderer:
    """Offscreen silhouette renderer: both arms + their base boards, built
    from the SAME i2rt yam model that FK / hand-eye calibration use.

    One model for everything: each arm is the viewers'
    i2rt yam_4310_linear model (the station's gripper, or ``gripper``, and
    the arm's own ZED Mini wrist camera and mount on link_6) attached at its
    CALIBRATED base pose (left arm at identity = the visualizer's world
    frame; right arm at the calibrated bimanual transform — not an idealized
    ±margin/2 placement). Each arm's v3 base board (the mesh that hooks over
    the base plate, marker insert included) is placed on its ArUco board
    frame: the calibrated ``link_to_aruco_transform`` offset, moved from the
    calibration model's base frame into the runtime one the arms and camera
    poses are in (``base_frame.LEGACY_TO_RUNTIME``). Renders are therefore
    self-consistent with the calibration at wrist range AND show the boards
    for scene-cam checks.

    Thread rules: own MjModel/MjData/EGL renderer — create and call from ONE
    dedicated thread only.
    """

    def __init__(
        self,
        T_right_in_left: Optional[np.ndarray],
        width: int = 320,
        gripper: Optional[str] = None,
        zed_wrist: Optional[Dict[str, bool]] = None,
    ) -> None:
        """``zed_wrist``: per arm, whether it carries the ZED Mini wrist camera the model draws (camera and mount).
        None draws it on both arms; an arm set False is drawn without one (a RealSense wrist camera, or none)."""
        from scipy.spatial.transform import Rotation as _R

        from raiden._xml_paths import WRIST_CAMERA_GEOM_PREFIX, get_yam_viz_xml_path
        from raiden.calibration.base_frame import LEGACY_TO_RUNTIME
        from raiden.calibration.boards import (
            link_to_aruco_transform,
            load_bimanual_configs,
        )

        exo_a1, exo_a2 = load_bimanual_configs()
        board_cfgs = {
            "right": exo_a1.links["larger_coarse_board"],
            "left": exo_a2.links["larger_coarse_board_arm2"],
        }
        if T_right_in_left is None:
            T_right_in_left = np.eye(4)
            T_right_in_left[1, 3] = -0.5915
        self.T_arm_in_world = {
            "left": np.eye(4),  # left base == world
            "right": np.asarray(T_right_in_left, dtype=np.float64),
        }

        parent = mujoco.MjSpec()

        def _quat_wxyz(Rm):
            return _R.from_matrix(Rm).as_quat()[[3, 0, 1, 2]]

        for side, prefix in (("left", "L_"), ("right", "R_")):
            T = self.T_arm_in_world[side]
            # Arms: attach the station's model (same kinematics as the FK
            # model; the station's gripper and this arm's wrist camera) at the
            # calibrated base pose.
            draw_cam = True if zed_wrist is None else bool(zed_wrist.get(side, True))
            child = mujoco.MjSpec.from_file(
                get_yam_viz_xml_path(side if draw_cam else None, gripper)
            )
            # The child's 'world' body (base pedestal geoms) merges into the
            # parent worldbody on attach and UNNAMED geoms get no prefix —
            # they'd fall through the side split and color wrong. Name them
            # with the prefix ourselves before attaching.
            for _b in child.bodies:
                if _b.name == "world":
                    for _i, _g in enumerate(_b.geoms):
                        if not _g.name:
                            _g.name = f"{prefix}base_geom{_i}"
            frame = parent.worldbody.add_frame(
                pos=T[:3, 3].tolist(), quat=_quat_wxyz(T[:3, :3]).tolist()
            )
            parent.attach(child, prefix=prefix, frame=frame)
            # Boards: the child's base body is MERGED into the parent's
            # worldbody WITHOUT the prefix on attach, which breaks
            # prefix-based side detection — so add board geoms directly to
            # the PARENT worldbody at their world pose, with prefixed geom
            # NAMES we can side-split on. The v3 board mesh is in its ArUco
            # board frame, so it goes exactly where the calibration puts the
            # marker: link_to_aruco_transform is in the calibration model's
            # base frame (10 mm above i2rt's), the arms here are in i2rt's.
            mesh_name = f"{prefix}board_mount"
            parent.add_mesh(
                name=mesh_name,
                file=str(robot_models.path("board", side)),
                inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL,
            )
            T_board = T @ LEGACY_TO_RUNTIME @ link_to_aruco_transform(board_cfgs[side])
            parent.worldbody.add_geom(
                name=f"{prefix}board_mount_geom",
                type=mujoco.mjtGeom.mjGEOM_MESH,
                meshname=mesh_name,
                pos=T_board[:3, 3].tolist(),
                quat=_quat_wxyz(T_board[:3, :3]).tolist(),
                contype=0,
                conaffinity=0,
            )
        cam = parent.worldbody.add_camera()
        cam.name = "overlay_cam"
        cam.fovy = 60.0
        self._model = parent.compile()
        self._data = mujoco.MjData(self._model)
        self._cam_id = self._model.cam("overlay_cam").id

        # qpos addresses per side (6 arm joints + finger sliders come from
        # the attached models' own joints, prefixed L_/R_).
        self._qadr: Dict[str, list] = {"left": [], "right": []}
        for j in range(self._model.njnt):
            jn = self._model.joint(j).name
            side = (
                "left"
                if jn.startswith("L_")
                else ("right" if jn.startswith("R_") else None)
            )
            if side:
                self._qadr[side].append((int(self._model.jnt_qposadr[j]), j))
        # Per-geom side for contour splitting. Check the geom's OWN name
        # first (board geoms live on the worldbody with prefixed names),
        # then the owning body's name (arm geoms live on prefixed bodies).
        side_arr = np.zeros(self._model.ngeom, dtype=np.int8)
        for g in range(self._model.ngeom):
            gn = self._model.geom(g).name or ""
            bn = self._model.body(int(self._model.geom_bodyid[g])).name or ""
            side_arr[g] = 1 if (gn.startswith("L_") or bn.startswith("L_")) else 0
        self._geom_side = side_arr
        # Each wrist camera (body + mount) in its own geom group: a view from
        # that camera turns its group off (the camera sits inside its body,
        # and the real one never sees its own mount).
        self._wrist_group = {"left": 4, "right": 5}
        for g in range(self._model.ngeom):
            gn = self._model.geom(g).name or ""
            for side, prefix in (("left", "L_"), ("right", "R_")):
                if gn.startswith(prefix + WRIST_CAMERA_GEOM_PREFIX):
                    self._model.geom_group[g] = self._wrist_group[side]
        self._W = width
        self._H = 0
        self._renderer: Optional["mujoco.Renderer"] = None

    def _drive(
        self, q_right: Optional[np.ndarray], q_left: Optional[np.ndarray]
    ) -> None:
        d, m = self._data, self._model
        for side, q7 in (("right", q_right), ("left", q_left)):
            if q7 is None:
                continue
            q7 = np.asarray(q7, dtype=np.float64)
            for k, (adr, j) in enumerate(self._qadr[side]):
                if k < 6:
                    d.qpos[adr] = q7[k]
                elif len(q7) > 6:
                    # Gripper slide joints: [0,1] -> physical range.
                    lo, hi = m.jnt_range[j]
                    d.qpos[adr] = lo + float(np.clip(q7[6], 0, 1)) * (hi - lo)
        mujoco.mj_forward(m, d)

    def contours(
        self,
        q_right: Optional[np.ndarray],
        q_left: Optional[np.ndarray],
        T_cam_in_world: np.ndarray,
        K: np.ndarray,
        orig_size: Tuple[int, int],
        wrist: Optional[str] = None,
    ) -> List[Tuple[str, np.ndarray]]:
        """Silhouette contours of the whole scene — both arms + boards — from
        the camera at ``T_cam_in_world`` (RENDER-world frame; compose with
        ``self.T_arm_in_world`` for arm-local poses like wrist hand-eyes).
        ``wrist`` ("left"/"right"): the camera is that arm's wrist camera, so
        that camera's own body and mount are left out.

        Returns ``[(side, contour), ...]`` with side in {'right','left'} and
        contours in normalized [0,1] image coords.
        """
        orig_w, orig_h = orig_size
        H_r = int(round(self._W * orig_h / orig_w))
        if self._renderer is None or H_r != self._H:
            if self._renderer is not None:
                try:
                    self._renderer.close()
                except Exception:
                    pass
            self._H = H_r
            self._renderer = mujoco.Renderer(self._model, height=self._H, width=self._W)
        self._drive(q_right, q_left)

        s = self._W / orig_w  # isotropic: square pixels
        Ks = K.copy().astype(np.float64) * s
        Ks[2, 2] = 1.0

        T_cam_in_world = np.asarray(T_cam_in_world)
        T_world_in_cam = np.linalg.inv(T_cam_in_world)
        self._data.cam_xpos[self._cam_id] = T_cam_in_world[:3, 3]
        flip = np.diag([1.0, -1.0, -1.0])
        self._data.cam_xmat[self._cam_id] = (flip @ T_world_in_cam[:3, :3]).T.reshape(
            -1
        )
        self._model.cam_fovy[self._cam_id] = float(
            np.degrees(2 * np.arctan(self._H / (2 * Ks[1, 1])))
        )

        opt = mujoco.MjvOption()  # default groups 0-2, plus the wrist cameras
        for side, group in self._wrist_group.items():
            opt.geomgroup[group] = side != wrist
        r = self._renderer
        r.enable_segmentation_rendering()
        r.update_scene(self._data, camera=self._cam_id, scene_option=opt)
        seg = r.render()
        r.disable_segmentation_rendering()

        geom_ids = seg[:, :, 0]
        dx = int(round(Ks[0, 2] - self._W / 2))
        dy = int(round(Ks[1, 2] - self._H / 2))
        norm = np.array([self._W, self._H], dtype=np.float32)
        out: List[Tuple[str, np.ndarray]] = []
        for side_idx, side_name in ((0, "right"), (1, "left")):
            valid = geom_ids >= 0
            fg = np.zeros(geom_ids.shape, np.uint8)
            sel = valid & (
                self._geom_side[np.clip(geom_ids, 0, len(self._geom_side) - 1)]
                == side_idx
            )
            fg[sel] = 255
            if dx or dy:
                M = np.float32([[1, 0, dx], [0, 1, dy]])
                fg = cv2.warpAffine(
                    fg, M, (self._W, self._H), flags=cv2.INTER_NEAREST, borderValue=0
                )
            found, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            out.extend((side_name, c.astype(np.float32) / norm) for c in found)
        return out


class RobotMeshLogger:
    """Load the MuJoCo robot model and log its meshes, driven by joint FK.

    ``log_static(prefix)`` logs the immutable mesh geometry once; ``update``
    runs FK for a set of joint positions and logs the per-geom transforms.  The
    geometry and transforms are logged as separate entities so transforms can
    update every frame while geometry stays static.

    ``gripper`` (a ``raiden.robot_models.GRIPPERS`` name) draws that gripper;
    None draws the station's (``raiden._config.gripper()``).
    """

    def __init__(self, gripper: Optional[str] = None) -> None:
        self._model: mujoco.MjModel = mujoco.MjModel.from_xml_path(
            _get_robot_xml(gripper)
        )
        self._data: mujoco.MjData = mujoco.MjData(self._model)
        self._visual_geoms: List[int] = []
        # (verts, faces, normals, color) per visual geom
        self._mesh_data: List[
            Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ] = []
        self._extract_meshes()

    def _extract_meshes(self) -> None:
        for i in range(self._model.ngeom):
            geom = self._model.geom(i)
            if int(geom.type) == mujoco.mjtGeom.mjGEOM_MESH and int(geom.dataid) >= 0:
                mesh_id = int(geom.dataid)
                v_start = self._model.mesh_vertadr[mesh_id]
                v_count = self._model.mesh_vertnum[mesh_id]
                f_start = self._model.mesh_faceadr[mesh_id]
                f_count = self._model.mesh_facenum[mesh_id]
                verts = self._model.mesh_vert[v_start : v_start + v_count].copy()
                normals = self._model.mesh_normal[v_start : v_start + v_count].copy()
                faces = self._model.mesh_face[f_start : f_start + f_count].copy()
                # Color by joint (matches time series plot colors)
                body_name = self._model.body(int(geom.bodyid)).name
                joint_idx = BODY_JOINT_MAP.get(body_name, -1)
                if joint_idx >= 0:
                    color = np.array(JOINT_COLORS[joint_idx], dtype=np.uint8)
                else:
                    color = np.array([180, 180, 180], dtype=np.uint8)
                self._visual_geoms.append(i)
                self._mesh_data.append((verts, faces, normals, color))

    def log_static(self, prefix: str) -> None:
        """Log mesh geometry once as static. Transforms update per-frame."""
        import rerun as rr

        for idx, geom_idx in enumerate(self._visual_geoms):
            verts, faces, normals, color = self._mesh_data[idx]
            rr.log(
                f"{prefix}/geom_{geom_idx}/mesh",
                rr.Mesh3D(
                    vertex_positions=verts,
                    triangle_indices=faces,
                    vertex_normals=normals,
                    albedo_factor=color,
                ),
                static=True,
            )

    def fk(self, joint_pos: np.ndarray) -> None:
        """Run MuJoCo FK for ``joint_pos`` (no logging)."""
        apply_joint_pos(self._model, self._data, joint_pos)

    def skeleton_points(
        self, joint_pos: np.ndarray, T_base: Optional[np.ndarray] = None
    ) -> List[Tuple[int, np.ndarray]]:
        """FK, then return ``[(joint_idx, world_xyz), ...]`` for every body in
        ``BODY_JOINT_MAP`` with a joint index, sorted base->tip. Used to draw a
        2D skeleton overlay on camera images (cheap: no rendering)."""
        self.fk(joint_pos)
        pts: List[Tuple[int, np.ndarray]] = []
        for b in range(self._model.nbody):
            jidx = BODY_JOINT_MAP.get(self._model.body(b).name, -1)
            if jidx < 0:
                continue
            p = self._data.xpos[b].copy()
            if T_base is not None:
                p = T_base[:3, :3] @ p + T_base[:3, 3]
            pts.append((jidx, p))
        pts.sort(key=lambda t: t[0])
        return pts

    def update(
        self, prefix: str, joint_pos: np.ndarray, T_base: Optional[np.ndarray] = None
    ) -> None:
        """Run MuJoCo FK for ``joint_pos`` and update per-geom transforms.

        ``T_base`` optionally rebases all geoms (e.g. the right arm into the
        left-arm base frame).
        """
        import rerun as rr

        self.fk(joint_pos)

        for geom_idx in self._visual_geoms:
            pos = self._data.geom_xpos[geom_idx].copy()
            rot = self._data.geom_xmat[geom_idx].reshape(3, 3).copy()
            if T_base is not None:
                pos = T_base[:3, :3] @ pos + T_base[:3, 3]
                rot = T_base[:3, :3] @ rot
            rr.log(
                f"{prefix}/geom_{geom_idx}",
                rr.Transform3D(translation=pos, mat3x3=rot),
            )


def viz_depth(depth_m: np.ndarray, percentile: int = 95) -> np.ndarray:
    """Plasma-colorize a depth map using inverse-depth mapping.

    Mirrors ``viz_depth`` / ``viz_inv_depth`` from AnyData:
    - compute inverse depth (1 / depth), masking zeros
    - normalize by the *percentile*-th value of valid pixels
    - apply plasma colormap; invalid pixels stay black

    Returns uint8 H×W×3.
    """
    inv = np.where(depth_m > 0, 1.0 / np.clip(depth_m, 1e-8, None), 0.0)
    valid = inv[inv > 0]
    normalizer = float(np.percentile(valid, percentile)) if len(valid) > 0 else 1.0
    inv_norm = (inv / (normalizer + 1e-6)).clip(0.0, 1.0)
    # cv2 COLORMAP_PLASMA produces BGR uint8
    colored_bgr = cv2.applyColorMap(
        (inv_norm * 255).astype(np.uint8), cv2.COLORMAP_PLASMA
    )
    colored_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)
    colored_rgb[inv == 0] = 0
    return colored_rgb


def reconstruct_points(
    depth_m: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    T_cam2world: np.ndarray,
) -> np.ndarray:
    """Unproject every pixel into world space.

    Returns all (H*W, 3) world-space points (including invalid ones so the
    caller can apply a uniform validity mask that aligns with flattened images).
    """
    H, W = depth_m.shape
    uu, vv = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    d = depth_m.reshape(-1)
    pts_cam = np.stack(
        [
            (uu.reshape(-1) - cx) * d / fx,
            (vv.reshape(-1) - cy) * d / fy,
            d,
            np.ones_like(d),
        ],
        axis=1,
    )  # (H*W, 4)
    pts_world = (T_cam2world @ pts_cam.T).T[:, :3]  # (H*W, 3)
    return pts_world
