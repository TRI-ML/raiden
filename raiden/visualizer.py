"""Live Rerun visualization for the raiden stack.

:class:`LiveVisualizer` pushes joint/camera data in real time during teleop, replay and serve.
Converted datasets (LeRobot repos written by ``rd convert``) are shown by
:mod:`raiden.dataset.viz` (``rd visualize``). Shared helpers (``start_web_viewer``,
``RobotMeshLogger``, depth/unproject and the joint-color tables) live in :mod:`raiden.viz_utils`.
"""

import json
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np

from raiden.viz_utils import (
    JOINT_COLORS as _JOINT_COLORS,
    RobotMeshLogger,
    start_web_viewer,
)


def _zed_wrist_cameras(config_file: Optional[str] = None) -> Optional[Dict[str, bool]]:
    """Per arm, whether to draw the viewer model's ZED Mini wrist camera and mount: yes unless camera.json gives
    that arm a RealSense wrist camera (or none). raiden-sim's cameras ("sim") model the stations' ZED Minis. None,
    drawing it on both arms as before, when camera.json can't be read."""
    try:
        from raiden._config import CAMERA_CONFIG
        from raiden.camera_config import CameraConfig

        path = config_file or CAMERA_CONFIG
        if not Path(path).exists():
            return None  # CameraConfig would create an empty camera.json; the viewer must not write one
        cfg = CameraConfig(path)
        out = {}
        for side in ("left", "right"):
            name = cfg.get_camera_by_role(f"{side}_wrist")
            out[side] = name is not None and cfg.get_camera_type(name) != "realsense"
        return out
    except Exception:
        return None


class LiveVisualizer:
    """Streams robot and camera data to a Rerun web viewer."""

    def __init__(
        self,
        web_port: int = 9877,
        grpc_port: Optional[int] = None,
        overlay_mode: bool = False,
        stream_width: int = 320,
    ):
        self.web_port = web_port
        self.grpc_port = grpc_port or web_port + 1
        # overlay_mode = lightweight visualize: ONLY the camera panels (with
        # the robot skeleton projected onto each image via the calibration)
        # + joint plots. No 3D entities at all (no meshes, frustums, clouds).
        self._overlay_mode = overlay_mode
        self.stream_width = int(stream_width)
        # Overlay mode: a DEDICATED render thread produces per-camera robot
        # silhouette contours at low Hz (own MjModel/MjData/EGL renderer —
        # MjData is not thread-safe and EGL contexts are thread-bound, so
        # neither the main thread's FK nor the camera stream threads may
        # touch it). Camera threads only draw the cached contour polylines.
        self._last_joint_pos: Dict[str, np.ndarray] = {}
        self._contours: Dict[str, list] = {}  # cam name -> contours
        self._wrist_cam_local: Dict[str, np.ndarray] = {}  # arm -> T in OWN base
        self._contour_stop = threading.Event()
        self._started = False
        self._left_trail: List[np.ndarray] = []
        self._right_trail: List[np.ndarray] = []
        self._max_trail_length = 500
        self._mesh: Optional[RobotMeshLogger] = None
        self._T_right_base: Optional[np.ndarray] = None
        self._T_cam2ee: Dict[str, np.ndarray] = {}
        # encoder zero offsets fitted with a wrist hand-eye (camera pose only)
        self._wrist_dq: Dict[str, np.ndarray] = {}
        self._cam_intrinsics: Dict[str, np.ndarray] = {}
        self._cam_image_size: Dict[str, tuple] = {}
        self._cam_arm: Dict[str, str] = {}
        self._cam_3d_path: Dict[str, str] = {}
        self._last_cam_pose: Dict[str, np.ndarray] = {}

    def start(self, calibration_file: Optional[str] = None) -> str:
        """Start the Rerun viewer and return the viewer URL."""
        import rerun as rr
        import rerun.blueprint as rrb

        # Bound the in-memory store: the viewer streams live and we log fresh
        # camera/point-cloud data every frame, so without a cap (and an
        # advancing timeline — see update_*), retained rows grow without bound
        # and eventually exhaust memory.  The limit evicts the oldest rows.
        server_uri, viewer_url = start_web_viewer(
            "raiden_live",
            web_port=self.web_port,
            grpc_port=self.grpc_port,
            memory_limit="256MiB",
            quiet=True,
        )

        self._started = True

        # Load calibration
        self._load_calibration(calibration_file)

        # Load MuJoCo model for FK and mesh visualization. In overlay mode we
        # still need it (FK for the 2D skeleton projection) but log no 3D.
        try:
            self._mesh = RobotMeshLogger()
            if not self._overlay_mode:
                self._mesh.log_static("world/left")
                self._mesh.log_static("world/right")
        except Exception as e:
            print(f"  Warning: could not load robot model for 3D view: {e}")
            self._mesh = None

        # Streamed frames are resized to stream_width at the SOURCE aspect
        # ratio (16:9 for HD720 ZEDs); scale intrinsics isotropically.
        _VIZ_W = self.stream_width
        _VIZ_H = int(round(_VIZ_W * 9 / 16))

        def _log_pinhole(cam_path: str, name: str, plane_dist: float) -> None:
            """Log the camera's intrinsics, scaled to the streamed resolution."""
            if name not in self._cam_intrinsics:
                return
            K = self._cam_intrinsics[name].copy()
            orig_w, orig_h = self._cam_image_size.get(name, (1280, 720))
            K[0, :] *= _VIZ_W / orig_w
            K[1, :] *= _VIZ_W / orig_w
            rr.log(
                f"{cam_path}/image",
                rr.Pinhole(
                    image_from_camera=K,
                    width=_VIZ_W,
                    height=_VIZ_H,
                    image_plane_distance=plane_dist,
                ),
                static=True,
            )

        # Wrist cameras: dynamic pose (updated per-frame via FK)
        for name, T_cam2ee in self._T_cam2ee.items():
            arm_side = self._cam_arm.get(name)
            if arm_side is None:
                continue
            prefix = "world/left" if arm_side == "left" else "world/right"
            cam_path = f"{prefix}/cam_{name}"
            self._cam_3d_path[name] = cam_path
            if not self._overlay_mode:
                _log_pinhole(cam_path, name, 0.05)

        # Scene cameras: static pose from calibration
        for name, T_pose in self._scene_cam_poses.items():
            cam_path = f"world/cam_{name}"
            self._cam_3d_path[name] = cam_path
            self._last_cam_pose[name] = T_pose

            if not self._overlay_mode:
                rr.log(
                    cam_path,
                    rr.Transform3D(
                        translation=T_pose[:3, 3],
                        mat3x3=T_pose[:3, :3],
                    ),
                    static=True,
                )
                _log_pinhole(cam_path, name, 0.1)

        # 2D camera panels, built dynamically from the calibrated cameras so any
        # newly calibrated camera (e.g. an added scene/ego camera) shows up
        # without editing this layout.  Known cameras get friendly names and a
        # stable order; anything else is appended with a title-cased name.
        _CAM_DISPLAY = {
            "scene_camera": "Scene",
            "left_wrist_camera": "Left Wrist",
            "right_wrist_camera": "Right Wrist",
        }
        cam_names = sorted(
            self._cam_intrinsics.keys(),
            key=lambda n: (
                n not in _CAM_DISPLAY,
                list(_CAM_DISPLAY).index(n) if n in _CAM_DISPLAY else 0,
                n,
            ),
        )
        camera_views = [
            rrb.Spatial2DView(
                origin=f"cameras/{name}",
                name=_CAM_DISPLAY.get(name, name.replace("_", " ").title()),
                contents="$origin",
            )
            for name in cam_names
        ]

        if self._overlay_mode:
            # Lightweight layout: ONLY the camera overlays (2x2 grid) + joint
            # plots. No 3D view.
            n = len(camera_views)
            rows = [camera_views[i : i + 2] for i in range(0, n, 2)]
            blueprint = rrb.Blueprint(
                rrb.Vertical(
                    rrb.Vertical(
                        *[rrb.Horizontal(*r) for r in rows],
                    ),
                    rrb.Horizontal(
                        rrb.TimeSeriesView(origin="joints/left", name="Left Joints"),
                        rrb.TimeSeriesView(origin="joints/right", name="Right Joints"),
                    ),
                    row_shares=[3, 1],
                ),
                rrb.BlueprintPanel(expanded=False),
                rrb.SelectionPanel(expanded=False),
                rrb.TimePanel(expanded=False),
            )
        else:
            # Full layout: 3D + cameras + joint plots
            blueprint = rrb.Blueprint(
                rrb.Horizontal(
                    rrb.Vertical(
                        rrb.Spatial3DView(
                            origin="world",
                            name="3D Scene",
                            background=[240, 240, 240],
                            eye_controls=rrb.EyeControls3D(
                                position=(0.9, -1.1, 0.5),
                                look_target=(0.15, 0.3, 0.15),
                                eye_up=(0.0, 0.0, 1.0),
                            ),
                        ),
                        rrb.Horizontal(
                            rrb.TimeSeriesView(
                                origin="joints/left", name="Left Joints"
                            ),
                            rrb.TimeSeriesView(
                                origin="joints/right", name="Right Joints"
                            ),
                        ),
                        row_shares=[3, 1],
                    ),
                    rrb.Vertical(
                        *camera_views,
                        row_shares=[1] * len(camera_views),
                    ),
                    column_shares=[3, 1],
                ),
                rrb.BlueprintPanel(expanded=True),
                rrb.SelectionPanel(expanded=False),
                rrb.TimePanel(expanded=False),
            )
        rr.send_blueprint(blueprint)

        print(f"\n{'=' * 60}")
        print("  LIVE VISUALIZER")
        print("=" * 60)
        print(f"  Web viewer: {viewer_url}")
        print(
            f"  SSH tunnel: ssh -L {self.web_port}:localhost:{self.web_port} "
            f"-L {self.grpc_port}:localhost:{self.grpc_port} <host>"
        )
        print("=" * 60 + "\n")

        if self._overlay_mode:
            threading.Thread(
                target=self._contour_render_loop,
                daemon=True,
                name="contour-render",
            ).start()

        return viewer_url

    def _load_calibration(self, calibration_file: Optional[str] = None) -> None:
        if calibration_file is None:
            from raiden._config import CALIBRATION_FILE

            calibration_file = CALIBRATION_FILE

        path = Path(calibration_file)
        if not path.exists():
            self._scene_cam_poses: Dict[str, np.ndarray] = {}
            return

        from raiden.calibration.base_frame import to_runtime

        with open(path) as f:
            calib = to_runtime(
                json.load(f)
            )  # same base frame as the FK the viewer draws

        bimanual = calib.get("bimanual_transform", {})
        mat = bimanual.get("right_base_to_left_base")
        if mat is not None:
            self._T_right_base = np.linalg.inv(np.array(mat, dtype=np.float64))

        cameras = calib.get("cameras", {})
        _WRIST_ARM = {"left_wrist_camera": "left", "right_wrist_camera": "right"}
        self._scene_cam_poses = {}
        for name, cam_data in cameras.items():
            he = cam_data.get("hand_eye_calibration", {})
            dq = None
            if he.get("success") and "rotation_matrix" in he:
                from raiden.calibration.joint_offsets import hand_eye_joint_offsets

                try:
                    dq = hand_eye_joint_offsets(he, name)
                except ValueError as e:
                    # a fit on another chain: no wrist pose rather than a wrong one
                    print(f"  Warning: {e}; not drawing {name}")
                    he = {}
            if he.get("success") and "rotation_matrix" in he:
                T = np.eye(4, dtype=np.float64)
                T[:3, :3] = np.array(he["rotation_matrix"])
                T[:3, 3] = np.array(he["translation_vector"]).flatten()
                self._T_cam2ee[name] = T
                if dq is not None:
                    self._wrist_dq[name] = dq

            # Scene camera: static extrinsics (camera pose in left_arm_base)
            ext = cam_data.get("extrinsics", {})
            if ext.get("success") and "rotation_matrix" in ext:
                T = np.eye(4, dtype=np.float64)
                T[:3, :3] = np.array(ext["rotation_matrix"])
                T[:3, 3] = np.array(ext["translation_vector"]).flatten()
                self._scene_cam_poses[name] = T

            intrinsics = cam_data.get("intrinsics", {})
            if "camera_matrix" in intrinsics:
                self._cam_intrinsics[name] = np.array(
                    intrinsics["camera_matrix"], dtype=np.float64
                )
                self._cam_image_size[name] = tuple(
                    intrinsics.get("image_size", [1280, 720])
                )

            if name in _WRIST_ARM:
                self._cam_arm[name] = _WRIST_ARM[name]

    def stop(self) -> None:
        self._started = False
        self._contour_stop.set()
        self._left_trail.clear()
        self._right_trail.clear()

    _JOINT_NAMES = [
        "joint_1",
        "joint_2",
        "joint_3",
        "joint_4",
        "joint_5",
        "joint_6",
        "gripper",
    ]

    def _log_joint_styles(self) -> None:
        """Log per-joint line colors once as static styling.

        ``SeriesLines`` colors never change, so re-sending them every frame is
        pure waste (it roughly triples the per-frame scalar-logging cost).  Log
        them a single time as static data instead.
        """
        if getattr(self, "_joint_styles_logged", False):
            return
        import rerun as rr

        for side in ("left", "right"):
            for i, name in enumerate(self._JOINT_NAMES):
                color = _JOINT_COLORS[i] if i < len(_JOINT_COLORS) else [180, 180, 180]
                rr.log(
                    f"joints/{side}/{name}",
                    rr.SeriesLines(colors=[color]),
                    static=True,
                )
        self._joint_styles_logged = True

    def _advance_time(self) -> None:
        """Advance the wall-clock timeline before logging.

        Logging to an advancing timeline (rather than letting everything pile
        onto Rerun's implicit row index) is what lets ``server_memory_limit``
        evict old rows — without it the store grows without bound.  A
        timestamp timeline is used so the joint/camera threads stay consistent
        without sharing a counter, and the time-series plots scroll correctly.
        """
        import rerun as rr

        rr.set_time("time", timestamp=time.time())

    def update_joints(
        self,
        left_joint_pos: Optional[np.ndarray] = None,
        right_joint_pos: Optional[np.ndarray] = None,
    ) -> None:
        """Update joint position scalars and 3D arm meshes."""
        if not self._started:
            return

        import rerun as rr

        self._advance_time()
        self._log_joint_styles()

        if left_joint_pos is not None:
            for i, val in enumerate(left_joint_pos):
                name = self._JOINT_NAMES[i] if i < len(self._JOINT_NAMES) else f"j{i}"
                rr.log(f"joints/left/{name}", rr.Scalars(float(val)))
            self._last_joint_pos["left"] = np.asarray(left_joint_pos, dtype=np.float64)
            if self._mesh is not None and not self._overlay_mode:
                self._mesh.update("world/left", left_joint_pos)
            self._update_wrist_camera("left", left_joint_pos)
            if not self._overlay_mode:
                self._update_ee_trail("left", left_joint_pos)

        if right_joint_pos is not None:
            for i, val in enumerate(right_joint_pos):
                name = self._JOINT_NAMES[i] if i < len(self._JOINT_NAMES) else f"j{i}"
                rr.log(f"joints/right/{name}", rr.Scalars(float(val)))
            self._last_joint_pos["right"] = np.asarray(
                right_joint_pos, dtype=np.float64
            )
            if self._mesh is not None and not self._overlay_mode:
                self._mesh.update("world/right", right_joint_pos, self._T_right_base)
            self._update_wrist_camera("right", right_joint_pos)
            if not self._overlay_mode:
                self._update_ee_trail("right", right_joint_pos)

    def _update_wrist_camera(self, arm_side: str, joint_pos: np.ndarray) -> None:
        """Update wrist camera 3D pose using i2rt FK + hand-eye calibration (and its joint offsets, if any)."""
        import rerun as rr

        cam_name = f"{arm_side}_wrist_camera"
        if cam_name not in self._T_cam2ee:
            return
        cam_path = self._cam_3d_path.get(cam_name)
        if cam_path is None:
            return

        # Use i2rt FK with grasp_site (same as the server).
        if not hasattr(self, "_i2rt_kin"):
            from i2rt.robots.kinematics import Kinematics
            from raiden._xml_paths import get_yam_4310_linear_xml_path

            self._i2rt_kin = Kinematics(get_yam_4310_linear_xml_path(), "grasp_site")

        q8 = np.zeros(8)
        q8[: len(joint_pos)] = joint_pos
        dq = self._wrist_dq.get(cam_name)
        if dq is not None:
            q8[:6] += dq  # camera pose only; the meshes and trail keep q
        T_base_to_ee = self._i2rt_kin.fk(q8)

        # Server computes: T = FK(q + dq) @ T_cam2ee = cam-to-world
        T_cam_local = T_base_to_ee @ self._T_cam2ee[cam_name]
        # Arm-local pose (own base frame) — the contour render thread
        # composes it with the render-world arm placement, so the camera is
        # always self-consistent with where that arm is rendered.
        self._wrist_cam_local[arm_side] = T_cam_local

        T_cam_pose = T_cam_local
        # Apply bimanual transform for right arm
        if arm_side == "right" and self._T_right_base is not None:
            T_cam_pose = self._T_right_base @ T_cam_pose

        self._last_cam_pose[cam_name] = T_cam_pose

        if self._overlay_mode:
            return  # pose cached for the 2D skeleton overlay; no 3D logging

        rr.log(
            cam_path,
            rr.Transform3D(
                translation=T_cam_pose[:3, 3],
                mat3x3=T_cam_pose[:3, :3],
            ),
        )

    def _update_ee_trail(self, arm_side: str, joint_pos: np.ndarray) -> None:
        """Compute EE position via FK and log trajectory trail."""
        import rerun as rr

        if not hasattr(self, "_i2rt_kin"):
            return

        q8 = np.zeros(8)
        q8[: len(joint_pos)] = joint_pos
        T_ee = self._i2rt_kin.fk(q8)
        ee_pos = T_ee[:3, 3].copy()

        if arm_side == "right" and self._T_right_base is not None:
            ee_pos = self._T_right_base[:3, :3] @ ee_pos + self._T_right_base[:3, 3]

        trail = self._left_trail if arm_side == "left" else self._right_trail
        trail.append(ee_pos.astype(np.float32))
        if len(trail) > self._max_trail_length:
            trail.pop(0)

        color = [[60, 120, 220]] if arm_side == "left" else [[220, 80, 60]]
        rr.log(
            f"world/trajectory/{arm_side}",
            rr.LineStrips3D(
                [np.array(trail, dtype=np.float32)], colors=color, radii=0.003
            ),
        )
        rr.log(
            f"world/trajectory/{arm_side}/current",
            rr.Points3D([ee_pos], colors=color, radii=0.01),
        )

    def _contour_render_loop(self, hz: float = 10.0) -> None:
        """Dedicated render thread: robot silhouette contours per camera.

        Renders each arm from each camera's calibrated pose at the panel
        stream rate (~10 Hz; a full 4-camera sweep measures ~5 ms, so this
        is a ~5% duty cycle — far from the continuous-render pattern that
        starved the motor CAN loop) and
        caches the contour polylines; camera stream threads only DRAW them.
        Owns its own model/data/EGL renderer — created in this thread because
        EGL contexts are thread-bound and MjData is not thread-safe.
        """
        from raiden.viz_utils import BimanualContourRenderer

        # ONE model for every camera: both i2rt arms (the same MJCF that FK /
        # hand-eye use) at the CALIBRATED bimanual transform, each with its
        # markerboard welded at the calibrated board offset.
        T_right_in_left = None
        if self._T_right_base is not None:
            T_right_in_left = self._T_right_base
        try:
            renderer = BimanualContourRenderer(
                T_right_in_left,
                width=max(320, self.stream_width),
                zed_wrist=_zed_wrist_cameras(),
            )
        except Exception as e:
            print(
                f"  Warning: contour renderer unavailable ({e}); "
                "overlay will show raw camera frames"
            )
            return
        period = 1.0 / hz
        while not self._contour_stop.is_set():
            t0 = time.monotonic()
            q_left = self._last_joint_pos.get("left")
            q_right = self._last_joint_pos.get("right")
            for name, K in list(self._cam_intrinsics.items()):
                orig = self._cam_image_size.get(name, (1280, 720))
                arm_side = self._cam_arm.get(name)
                try:
                    if arm_side is not None:
                        # Wrist cam: arm-local pose FK(q) @ T_ee_cam composed
                        # with THAT arm's calibrated world placement — the
                        # render world uses the same calibrated transform, so
                        # this stays exactly self-consistent.
                        T_local = self._wrist_cam_local.get(arm_side)
                        if T_local is None:
                            continue
                        T_cam_in_world = renderer.T_arm_in_world[arm_side] @ T_local
                    else:
                        # Scene cam: calibrated pose in left base == world.
                        T_cam_in_world = self._last_cam_pose.get(name)
                        if T_cam_in_world is None:
                            continue
                    cs = renderer.contours(
                        q_right, q_left, T_cam_in_world, K, orig, wrist=arm_side
                    )
                except Exception:
                    continue
                self._contours[name] = cs
            dt = time.monotonic() - t0
            self._contour_stop.wait(max(0.02, period - dt))

    _OVERLAY_COLORS = {"left": (60, 120, 220), "right": (220, 80, 60)}

    def _draw_contour_overlay(self, name: str, rgb: np.ndarray) -> np.ndarray:
        """Draw the cached robot silhouette contours onto this camera frame.

        Contours are cached in NORMALIZED [0,1] image coords; scale to this
        frame's pixels. Contour hugging the physical arm = calibration good;
        a consistent offset = extrinsic/hand-eye error.
        """
        contours = self._contours.get(name)
        if not contours:
            return rgb
        H, W = rgb.shape[:2]
        scale = np.array([W, H], dtype=np.float32)
        out = np.ascontiguousarray(rgb.copy())
        for side, c in contours:
            cpx = (c * scale).astype(np.int32)
            cv2.drawContours(out, [cpx], -1, self._OVERLAY_COLORS[side], 2, cv2.LINE_AA)
        return out

    def update_camera(
        self,
        name: str,
        rgb: np.ndarray,
        depth: Optional[np.ndarray] = None,
    ) -> None:
        """Update camera feed (2D panel + 3D frustum + optional point cloud)."""
        if not self._started:
            return

        import rerun as rr

        self._advance_time()

        if self._overlay_mode:
            rgb = self._draw_contour_overlay(name, rgb)

        # 2D panel image
        rr.log(f"cameras/{name}", rr.Image(rgb))

        if self._overlay_mode:
            return  # no 3D frustum image, no point cloud

        # 3D frustum image
        cam_path = self._cam_3d_path.get(name)
        if cam_path:
            rr.log(f"{cam_path}/image", rr.Image(rgb))

        # Point cloud from depth (subsampled for real-time performance)
        if depth is not None and name in self._cam_intrinsics:
            T_c2w = self._last_cam_pose.get(name)
            if T_c2w is None:
                return

            K = self._cam_intrinsics[name]
            # Downsample to ~80x60 for point cloud (every 4th pixel of 320x240)
            _PC_W, _PC_H = 80, 60
            orig_w, orig_h = self._cam_image_size.get(name, (1280, 720))
            fx = K[0, 0] * _PC_W / orig_w
            fy = K[1, 1] * _PC_H / orig_h
            cx = K[0, 2] * _PC_W / orig_w
            cy = K[1, 2] * _PC_H / orig_h

            depth_small = cv2.resize(
                depth, (_PC_W, _PC_H), interpolation=cv2.INTER_NEAREST
            )
            rgb_small = cv2.resize(rgb, (_PC_W, _PC_H), interpolation=cv2.INTER_NEAREST)

            # Unproject + transform
            uu, vv = np.meshgrid(
                np.arange(_PC_W, dtype=np.float32),
                np.arange(_PC_H, dtype=np.float32),
            )
            d = depth_small.reshape(-1)
            valid = np.isfinite(d) & (d > 0.1) & (d < 3.0)
            pts_cam = np.stack(
                [
                    (uu.reshape(-1)[valid] - cx) * d[valid] / fx,
                    (vv.reshape(-1)[valid] - cy) * d[valid] / fy,
                    d[valid],
                    np.ones(valid.sum(), dtype=np.float32),
                ],
                axis=1,
            )
            pts_world = (T_c2w @ pts_cam.T).T[:, :3]

            colors = rgb_small.reshape(-1, 3)[valid]
            rr.log(
                f"world/points/{name}",
                rr.Points3D(pts_world, colors=colors, radii=0.005),
            )
