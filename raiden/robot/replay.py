"""Replay recorded arm motion.

Two sources:

Raw (a recording directory with ``robot_data.npz``, :func:`run_replay`)
    Joint commands are streamed directly at the original ~100 Hz timing,
    resampled to ``control_hz``.  No IK is required.

LeRobot (an episode of a repo written by ``rd convert``, :func:`run_lerobot_replay`)
    The commanded EE poses (``action.ee_pose``, dataset fps, world = left-arm base frame) are
    loaded, the right arm's brought back into its own base with the episode's
    ``T_left_from_right``, IK is solved at each frame and the result interpolated to
    ``control_hz``; the grippers come from ``action``. Replaying through IK checks the poses the
    dataset ships, not just the joints.

    The IK keyframe layout is::

        [l_pos(3), l_rot9(9), l_gripper(1), r_pos(3), r_rot9(9), r_gripper(1)]

    each arm's pose in its own base frame.
"""

import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, List, Optional, Tuple

if TYPE_CHECKING:
    from raiden.visualizer import LiveVisualizer

import numpy as np
from i2rt.robots.kinematics import Kinematics

from raiden._xml_paths import get_yam_4310_linear_xml_path
from raiden.robot.controller import RobotController, smooth_move_joints


def _load_raw_joints(
    ep_dir: Path,
) -> tuple[np.ndarray, Optional[np.ndarray], np.ndarray]:
    """Load joint commands from a raw ``robot_data.npz`` file.

    Returns:
        joints_l: (N, 7) float32 — left arm commanded joint positions.
        joints_r: (N, 7) float32 or None — right arm commanded joint positions.
        timestamps: (N,) int64 nanoseconds.
    """
    npz_path = ep_dir / "robot_data.npz"
    if not npz_path.exists():
        raise FileNotFoundError(f"No robot_data.npz in {ep_dir}")
    data = np.load(npz_path)
    joints_l = data["follower_l_joint_cmd"].astype(np.float32)
    joints_r_raw = data.get("follower_r_joint_cmd")
    joints_r = joints_r_raw.astype(np.float32) if joints_r_raw is not None else None
    timestamps = data["timestamps"].astype(np.int64)
    return joints_l, joints_r, timestamps


def _resample_joints(
    joints: np.ndarray,
    timestamps_ns: np.ndarray,
    control_hz: int,
) -> np.ndarray:
    """Resample a joint trajectory from variable-rate timestamps to ``control_hz``."""
    t_src = timestamps_ns / 1e9
    n_out = int(round((t_src[-1] - t_src[0]) * control_hz)) + 1
    t_fine = np.linspace(t_src[0], t_src[-1], n_out)
    return np.stack(
        [np.interp(t_fine, t_src, joints[:, d]) for d in range(joints.shape[1])],
        axis=1,
    ).astype(np.float32)


def lerobot_ik_keyframes(ep) -> np.ndarray:
    """(N, 26) IK keyframes of a LeRobot episode (:class:`raiden.dataset.reader.RepoEpisode`):
    commanded EE poses, each arm in its own base frame, and the commanded grippers."""
    ee = ep.column("action.ee_pose").astype(np.float64)  # (N, 24), world frame
    cmd = ep.column("action").astype(np.float64)  # (N, 14)
    if (
        "T_left_from_right" not in ep.record
        or ep.record.get("episode_id") != ep.episode_id
    ):
        raise ValueError(
            f"{ep.episode_id}: missing or mismatched Raiden frame metadata"
        )
    # An explicit null means the converter kept right-arm poses in their own base.
    T_lr = ep.T_left_from_right
    T_rl = np.linalg.inv(T_lr) if T_lr is not None else np.eye(4)
    n = len(ee)
    T_r = np.tile(np.eye(4), (n, 1, 1))
    T_r[:, :3, 3] = ee[:, 12:15]
    T_r[:, :3, :3] = ee[:, 15:24].reshape(-1, 3, 3)
    T_r = T_rl @ T_r
    right = np.concatenate([T_r[:, :3, 3], T_r[:, :3, :3].reshape(n, 9)], axis=1)
    return np.concatenate(
        [ee[:, 0:12], cmd[:, 6:7], right, cmd[:, 13:14]], axis=1
    ).astype(np.float32)


def _pose_from_action(action_vec: np.ndarray, offset: int) -> np.ndarray:
    """Extract a 4×4 TCP pose from a 26-D action vector.

    Args:
        action_vec: (26,) array.
        offset: 0 for left arm, 13 for right arm.
    """
    pos = action_vec[offset : offset + 3].astype(np.float64)
    rot = action_vec[offset + 3 : offset + 12].reshape(3, 3).astype(np.float64)
    T = np.eye(4)
    T[:3, 3] = pos
    T[:3, :3] = rot
    return T


def _get_kinematics() -> Kinematics:
    return Kinematics(get_yam_4310_linear_xml_path(), "grasp_site")


def _ik_miss(
    kin: Kinematics, q6: np.ndarray, target_pose: np.ndarray
) -> Tuple[float, float]:
    """How far the TCP at joints ``q6`` is from ``target_pose``: (millimetres, degrees)."""
    nq = kin._configuration.model.nq
    q = np.zeros(nq, dtype=np.float64)
    q[:6] = q6
    T = np.asarray(kin.fk(q), dtype=np.float64)
    pos_mm = float(np.linalg.norm(T[:3, 3] - target_pose[:3, 3]) * 1e3)
    cos = (np.trace(T[:3, :3].T @ target_pose[:3, :3]) - 1.0) / 2.0
    return pos_mm, float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


class _IKMisses:
    """The keyframes where one arm's IK did not reach its pose, and by how much."""

    def __init__(self, arm: str) -> None:
        self.arm = arm
        self.frames: List[int] = []
        self.pos_mm: List[float] = []
        self.rot_deg: List[float] = []

    def add(self, frame: int, miss: Tuple[float, float]) -> None:
        self.frames.append(frame)
        self.pos_mm.append(miss[0])
        self.rot_deg.append(miss[1])

    def report(self, n_keys: int) -> str:
        if not self.frames:
            return f"IK: {self.arm} arm reached all {n_keys} keyframes"
        w = int(np.argmax(self.pos_mm))
        return (
            f"⚠ IK: {self.arm} arm missed {len(self.frames)} of {n_keys} keyframes "
            f"(median {np.median(self.pos_mm):.1f} mm; worst {self.pos_mm[w]:.1f} mm, "
            f"{max(self.rot_deg):.2f}° at keyframe {self.frames[w]}). Those frames replay at "
            "the closest pose IK found; a commanded joint past the IK model's limits is the "
            "usual cause."
        )


def _fk_ee_xyz(kin: Kinematics, q6: np.ndarray) -> np.ndarray:
    """Return (3,) EE position from 6-DOF arm joints."""
    nq = kin._configuration.model.nq
    q = np.zeros(nq, dtype=np.float64)
    q[:6] = q6
    return kin.fk(q)[:3, 3].astype(np.float32)


def _ik_6dof(
    kin: Kinematics, target_pose: np.ndarray, init_q: np.ndarray
) -> Tuple[bool, np.ndarray]:
    """IK wrapper that pads init_q to model nq and returns only the 6 arm joints."""
    nq = kin._configuration.model.nq
    if len(init_q) < nq:
        q_full = np.zeros(nq, dtype=np.float64)
        q_full[: len(init_q)] = init_q
        init_q = q_full
    success, q = kin.ik(target_pose, "grasp_site", init_q=init_q)
    return success, q[:6]


def _solve_ik_sequence(
    actions: np.ndarray,
    use_right: bool,
    robot_l_init: np.ndarray,
    robot_r_init: Optional[np.ndarray],
    control_hz: int,
    camera_hz: float = 30,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """IK all keyframes then upsample to control_hz.

    Action poses are stored per-arm in each arm's own base frame, so no
    coordinate transform is needed before IK. A keyframe IK can't reach replays at the
    closest pose it found; each arm's misses are reported (count, median and worst).
    Non-finite joints stop the replay.

    Returns:
        traj_l: (M, 7) float32 joint trajectory for left arm.
        traj_r: (M, 7) float32 or None if right arm not used.
    """
    n_keys = len(actions)

    print("Setting up i2rt IK...")
    kin = _get_kinematics()

    # Seed joint states from the current robot positions (6 arm joints).
    q_l = robot_l_init[:6].copy().astype(np.float64)
    q_r = (
        robot_r_init[:6].copy().astype(np.float64) if robot_r_init is not None else None
    )

    print(f"Solving IK for {n_keys} keyframes...")
    keys_l = np.zeros((n_keys, 6), dtype=np.float64)
    keys_r = np.zeros((n_keys, 6), dtype=np.float64) if use_right else None
    grips_l = actions[:, 12].astype(np.float32)
    grips_r = actions[:, 25].astype(np.float32) if use_right else None

    misses_l = _IKMisses("left")
    misses_r = _IKMisses("right") if use_right and q_r is not None else None
    for i, act in enumerate(actions):
        T_tcp_l = _pose_from_action(act, offset=0)
        ok, q_l = _ik_6dof(kin, T_tcp_l, q_l)
        if not np.isfinite(q_l).all():
            raise RuntimeError(f"keyframe {i}: left arm IK returned non-finite joints")
        if not ok:
            misses_l.add(i, _ik_miss(kin, q_l, T_tcp_l))
        keys_l[i] = q_l

        if misses_r is not None:
            T_tcp_r = _pose_from_action(act, offset=13)
            ok, q_r = _ik_6dof(kin, T_tcp_r, q_r)
            if not np.isfinite(q_r).all():
                raise RuntimeError(
                    f"keyframe {i}: right arm IK returned non-finite joints"
                )
            if not ok:
                misses_r.add(i, _ik_miss(kin, q_r, T_tcp_r))
            keys_r[i] = q_r

        if (i + 1) % 30 == 0 or i == n_keys - 1:
            print(f"  IK {i + 1}/{n_keys}", end="\r", flush=True)
    print()
    for misses in (misses_l, misses_r):
        if misses is not None:
            print(misses.report(n_keys))

    # Append gripper channel to arm joints.
    def _to_mujoco_7d(keys: np.ndarray, grips: np.ndarray) -> np.ndarray:
        return np.concatenate(
            [keys.astype(np.float32), grips[:, None]], axis=1
        )  # (N, 7)

    traj_l_keys = _to_mujoco_7d(keys_l, grips_l)
    traj_r_keys = (
        _to_mujoco_7d(keys_r, grips_r) if use_right and keys_r is not None else None
    )

    # Round the total duration once, preserving fractional frame and control rates.
    times_ns = np.arange(n_keys, dtype=np.float64) * (1e9 / camera_hz)
    traj_l = _resample_joints(traj_l_keys, times_ns, control_hz)
    traj_r = (
        _resample_joints(traj_r_keys, times_ns, control_hz)
        if traj_r_keys is not None
        else None
    )
    return traj_l, traj_r


def run_replay(
    recording_dir: Path,
    arms: str = "bimanual",
    speed: float = 1.0,
    control_hz: int = 150,
    stride: int = 1,
    visualize: bool = False,
    full_3d: bool = False,
) -> None:
    """Replay a raw recording: stream its joint commands (no IK).

    Args:
        recording_dir: A recording directory (``robot_data.npz``).
        arms: ``"bimanual"`` or ``"single"`` (left only).
        speed: Playback speed multiplier.  1.0 = real-time.
        control_hz: Command rate for streaming (default 150 Hz).
        stride: Subsample every N-th sample (default 1 = native rate).
    """
    if not (recording_dir / "robot_data.npz").exists():
        raise FileNotFoundError(
            f"No robot_data.npz in {recording_dir} (a LeRobot repo: --source lerobot)"
        )
    _run_raw_replay(
        recording_dir,
        arms=arms,
        speed=speed,
        control_hz=control_hz,
        stride=stride,
        visualize=visualize,
        full_3d=full_3d,
    )


def run_lerobot_replay(
    repo,
    episode,
    arms: str = "bimanual",
    speed: float = 1.0,
    control_hz: int = 150,
    stride: int = 1,
    visualize: bool = False,
    full_3d: bool = False,
) -> None:
    """Replay an episode of a LeRobot repo written by ``rd convert``, through IK.

    Args:
        repo: The repo directory.
        episode: Its episode_id or episode_index.
        stride: Use every N-th frame (default 1 = 30 fps, 3 = 10 Hz).
    """
    from raiden.dataset.reader import Repo

    ep = Repo(repo).episode(episode)
    _run_ik_replay(
        lerobot_ik_keyframes(ep),
        f"{ep.episode_id} (episode_index {ep.index})",
        arms=arms,
        speed=speed,
        control_hz=control_hz,
        camera_hz=ep.repo.fps,
        stride=stride,
        visualize=visualize,
        full_3d=full_3d,
    )


def _run_raw_replay(
    recording_dir: Path,
    arms: str = "bimanual",
    speed: float = 1.0,
    control_hz: int = 150,
    stride: int = 1,
    visualize: bool = False,
    full_3d: bool = False,
) -> None:
    """Replay directly from raw joint commands in robot_data.npz (no IK)."""
    joints_l, joints_r, timestamps = _load_raw_joints(recording_dir)
    use_right = arms == "bimanual" and joints_r is not None

    if stride > 1:
        joints_l = joints_l[::stride]
        joints_r = joints_r[::stride] if joints_r is not None else None
        timestamps = timestamps[::stride]

    traj_l = _resample_joints(joints_l, timestamps, control_hz)
    traj_r = _resample_joints(joints_r, timestamps, control_hz) if use_right else None

    n_frames = len(traj_l)
    duration_s = (timestamps[-1] - timestamps[0]) / 1e9
    print(f"Recording : {recording_dir.name}  (raw)")
    print(f"Samples   : {len(joints_l)}  ({duration_s:.1f} s, stride={stride})")
    print(f"Control Hz: {control_hz} Hz  ({n_frames} frames after resample)")
    print(f"Arms      : {arms}")
    print(f"Speed     : {speed}x")

    # Open cameras + visualizer BEFORE the robot (USB/CAN contention).
    viz, cameras, cam_stop_event = _setup_visualization(visualize, full_3d)
    try:
        _stream_trajectories(
            traj_l,
            traj_r,
            use_right=use_right,
            speed=speed,
            control_hz=control_hz,
            viz=viz,
            cameras=cameras,
            cam_stop_event=cam_stop_event,
        )
    finally:
        cam_stop_event.set()
        if viz is not None:
            viz.stop()
        for cam in cameras:
            cam.close()


def _run_ik_replay(
    actions: np.ndarray,
    name: str,
    arms: str = "bimanual",
    speed: float = 1.0,
    control_hz: int = 150,
    camera_hz: float = 30,
    stride: int = 1,
    visualize: bool = False,
    full_3d: bool = False,
) -> None:
    """Replay (N, 26) EE-pose keyframes (each arm in its own base frame) through IK."""
    use_right = arms == "bimanual"

    if stride < 1 or not all(
        np.isfinite(v) and v > 0 for v in (speed, camera_hz, control_hz)
    ):
        raise ValueError("Replay requires positive stride, speed and frame rates")
    if not len(actions) or not np.isfinite(actions).all():
        raise ValueError("Replay requires nonempty, finite keyframes")
    if stride > 1:
        actions = actions[::stride]
    effective_hz = camera_hz / stride
    n_keys = len(actions)
    duration_s = (n_keys - 1) / effective_hz
    print(f"Episode   : {name}  (LeRobot, IK)")
    print(
        f"Keyframes : {n_keys}  ({duration_s:.1f} s at {effective_hz:g} fps, stride={stride})"
    )
    print(f"Control Hz: {control_hz} Hz  (upsample ×{control_hz / effective_hz:g})")
    print(f"Arms      : {arms}")
    print(f"Speed     : {speed}x")

    # Open cameras + visualizer BEFORE the robot (USB/CAN contention).
    viz, cameras, cam_stop_event = _setup_visualization(visualize, full_3d)

    robot = RobotController(
        use_right_follower=use_right,
        use_left_follower=True,
        use_right_leader=False,
        use_left_leader=False,
    )
    robot.initialize_robots()

    try:
        robot_l_init = (
            robot.follower_l.get_joint_pos() if robot.follower_l else np.zeros(7)
        )
        robot_r_init = (
            robot.follower_r.get_joint_pos()
            if (use_right and robot.follower_r)
            else None
        )

        traj_l, traj_r = _solve_ik_sequence(
            actions,
            use_right=use_right and robot.follower_r is not None,
            robot_l_init=robot_l_init,
            robot_r_init=robot_r_init,
            control_hz=control_hz,
            camera_hz=effective_hz,
        )

        _stream_trajectories(
            traj_l,
            traj_r,
            use_right=use_right,
            speed=speed,
            control_hz=control_hz,
            robot=robot,
            viz=viz,
            cameras=cameras,
            cam_stop_event=cam_stop_event,
        )
    except KeyboardInterrupt:
        print("\nReplay interrupted.")
    finally:
        cam_stop_event.set()
        if viz is not None:
            viz.stop()
        for cam in cameras:
            cam.close()
        robot.move_to_home_positions()
        robot.close()


def _setup_visualization(
    visualize: bool,
    full_3d: bool = False,
) -> Tuple[Optional["LiveVisualizer"], List, threading.Event]:
    """Open cameras and start the live visualizer.

    IMPORTANT: this must be called *before* the robot arms are initialized.
    Opening the ZED cameras saturates USB bandwidth, which starves the CAN bus
    and drops the motors ("loss communication").  Teleop opens cameras before
    robot init for exactly this reason (see teleop.py).

    Returns ``(viz, cameras, cam_stop_event)``.  ``viz`` is None when
    visualization is disabled; camera failure is non-fatal (joints still show).
    """
    cam_stop_event = threading.Event()
    if not visualize:
        return None, [], cam_stop_event

    from raiden.visualizer import LiveVisualizer

    cameras: List = []
    try:
        from raiden.recorder import load_cameras_from_config

        # Depth (pointclouds) only in the full-3D view; the default
        # contour view doesn't need NEURAL depth.
        cameras = load_cameras_from_config(enable_depth=full_3d)
    except Exception as e:
        print(f"  Warning: could not open cameras for visualization: {e}")

    viz = LiveVisualizer(overlay_mode=not full_3d)
    viz.start()

    if cameras:
        from raiden.robot.teleop import _camera_stream_loop

        for cam in cameras:
            threading.Thread(
                target=_camera_stream_loop,
                args=(cam, viz, cam_stop_event),
                daemon=True,
            ).start()

    return viz, cameras, cam_stop_event


def _stream_trajectories(
    traj_l: np.ndarray,
    traj_r: Optional[np.ndarray],
    use_right: bool,
    speed: float,
    control_hz: int,
    recording_dir: Optional[Path] = None,
    robot: Optional["RobotController"] = None,
    viz: Optional["LiveVisualizer"] = None,
    cameras: Optional[List] = None,
    cam_stop_event: Optional[threading.Event] = None,
) -> None:
    """Connect to (or reuse) the robot, move to start, then stream joint trajectories.

    If *robot* is None a new ``RobotController`` is created and closed when
    done.  Pass an already-initialized controller to avoid reconnecting.

    The live visualizer must be set up via ``_setup_visualization`` *before*
    the robot is initialized (USB/CAN contention) and passed in here.  It
    renders the 3D robot mesh, joint plots, EE trails and camera feeds; on top
    of that we overlay the *commanded* EE trajectory for comparison against the
    robot's *actual* motion (the visualizer's own trail).
    """
    owns_robot = robot is None
    if owns_robot:
        robot = RobotController(
            use_right_follower=use_right,
            use_left_follower=True,
            use_right_leader=False,
            use_left_leader=False,
        )
        robot.initialize_robots()

    cameras = cameras or []
    if cam_stop_event is None:
        cam_stop_event = threading.Event()
    rr_kin = _get_kinematics() if viz is not None else None
    cmd_pts_l: list = []
    cmd_pts_r: list = []
    log_every = max(1, control_hz // 30)  # downsample to ~30 Hz for Rerun

    n_frames = len(traj_l)
    try:
        # ── move to start pose ─────────────────────────────────────────────
        print("\nMoving to start position...")
        threads = []
        if robot.follower_l is not None:
            threads.append(
                threading.Thread(
                    target=smooth_move_joints,
                    args=(robot.follower_l, traj_l[0]),
                    kwargs={"time_interval_s": 3.0, "steps": 100},
                )
            )
        if use_right and robot.follower_r is not None and traj_r is not None:
            threads.append(
                threading.Thread(
                    target=smooth_move_joints,
                    args=(robot.follower_r, traj_r[0]),
                    kwargs={"time_interval_s": 3.0, "steps": 100},
                )
            )
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        # ── stream at control_hz ───────────────────────────────────────────
        print("Replaying... (Ctrl-C to stop)\n")
        dt_s = 1.0 / (control_hz * speed)
        t_start = time.monotonic()

        for i in range(n_frames):
            t_target = t_start + i * dt_s
            sleep = t_target - time.monotonic()
            if sleep > 0:
                time.sleep(sleep)

            if robot.follower_l is not None:
                robot.follower_l.command_joint_pos(traj_l[i])
            if use_right and robot.follower_r is not None and traj_r is not None:
                robot.follower_r.command_joint_pos(traj_r[i])

            if viz is not None and i % log_every == 0:
                import rerun as rr

                # Drive the live visualizer with the robot's *actual* joint
                # state — this renders the 3D mesh, joint plots and EE trails.
                act_l = (
                    robot.follower_l.get_joint_pos()
                    if robot.follower_l is not None
                    else None
                )
                act_r = (
                    robot.follower_r.get_joint_pos()
                    if (use_right and robot.follower_r is not None)
                    else None
                )
                viz.update_joints(left_joint_pos=act_l, right_joint_pos=act_r)

                # Overlay the commanded EE trajectory (green) for comparison
                # against the visualizer's actual EE trails (blue=left, red=right).
                cmd_pts_l.append(_fk_ee_xyz(rr_kin, traj_l[i, :6]))
                rr.log(
                    "world/trajectory/commanded/left",
                    rr.LineStrips3D([cmd_pts_l], colors=[[0, 220, 0]], radii=0.003),
                )

                if use_right and traj_r is not None:
                    # Right-arm FK is in the right-arm base frame; rebase into the
                    # left-arm base frame (the world origin) so the commanded right
                    # path isn't drawn on top of the left arm.
                    r_pt = _fk_ee_xyz(rr_kin, traj_r[i, :6])
                    if viz._T_right_base is not None:
                        r_pt = (
                            viz._T_right_base[:3, :3] @ r_pt + viz._T_right_base[:3, 3]
                        ).astype(np.float32)
                    cmd_pts_r.append(r_pt)
                    rr.log(
                        "world/trajectory/commanded/right",
                        rr.LineStrips3D([cmd_pts_r], colors=[[0, 220, 0]], radii=0.003),
                    )

            if i % 150 == 0:
                elapsed = time.monotonic() - t_start
                total_s = n_frames * dt_s
                print(
                    f"  {i}/{n_frames} frames  "
                    f"({elapsed:.1f} s elapsed / {total_s:.1f} s total)",
                    end="\r",
                )

        print(f"\nReplay complete ({n_frames} frames at {control_hz} Hz).")

    except KeyboardInterrupt:
        print("\nReplay interrupted.")
    finally:
        # Camera/visualizer teardown is owned by the caller;
        # here we only release a robot we created.
        if owns_robot:
            robot.move_to_home_positions()
            robot.close()
