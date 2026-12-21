"""VR end-effector pose teleop: the per-arm control loops.

Moved out of ``RobotController`` so the controller keeps only the arms, safety
and e-stop. ``VRTeleop`` drives a ``RobotController``'s followers from a
:class:`~raiden.control.vr.source.VRSource` with clutched pose following and
J-PARSE IK, and registers itself so the controller's ``stop_teleoperation()``
and ``emergency_stop()`` reach it.
"""

from __future__ import annotations

import json
import threading
import time
from typing import TYPE_CHECKING, Optional, Tuple

import jax.numpy as jnp
import jaxlie
import numpy as np
from scipy.spatial.transform import Rotation

from raiden.robot.controller import _T_LINK6_TO_TCP, _setup_pyroki

if TYPE_CHECKING:
    from raiden.control.vr.source import VRSource
    from raiden.robot.controller import RobotController

# Gripper command speed for VR teleop. The trigger is an absolute gripper
# setpoint rather than a rate button, so it may move faster: full stroke in
# 0.5 s.
_VR_GRIPPER_SPEED = 2.0

# VR teleop bounds. The target grasp pose leads the arm by at most this much, so
# a jump in tracking or a hand out of reach cannot ask the IK for a large step.
_VR_MAX_LEAD_M = 0.15
_VR_MAX_LEAD_RAD = np.pi / 4
# Before each IK step the virtual arm state is pulled back to within this many
# radians of the measured joints, so an arm blocked by contact does not wind up
# a large command (it leads by at most this plus one IK step).
_VR_MAX_JOINT_LEAD = 0.2
# A held controller that moves farther than this between two control ticks did
# not move: its tracking snapped (lost, then found again). The clutch re-anchors
# there rather than have the arm chase the snap.
_VR_MAX_HAND_STEP_M = 0.08
_VR_MAX_HAND_STEP_RAD = 0.5


def grasp_point_transforms(gripper: Optional[str] = None) -> Tuple[np.ndarray, ...]:
    """``(T_tcp_to_grasp, T_link6_to_grasp, T_grasp_to_link6)`` for ``gripper``
    (None = the station's, ``raiden._config.gripper()``).

    The grasp point VR teleop moves with the hand sits in the tcp_site frame,
    out along the gripper axis between the jaw tips (``Gripper.grasp_point_m``):
    144.7 mm with the Fin-Ray fingers, 134.7 mm (i2rt's grasp_site) with the
    stock jaws. Turning the hand turns the gripper about what it holds;
    SpaceMouse teleop moves tcp_site itself, whatever the gripper.
    """
    from raiden import robot_models
    from raiden._config import gripper as configured

    name = gripper or configured()
    if name not in robot_models.GRIPPERS:
        raise ValueError(
            f"gripper must be one of {tuple(robot_models.GRIPPERS)}, got {name!r}"
        )
    spec = robot_models.GRIPPERS[name]
    T_tcp_to_grasp = np.eye(4)
    T_tcp_to_grasp[2, 3] = spec.grasp_point_m
    T_link6_to_grasp = _T_LINK6_TO_TCP @ T_tcp_to_grasp
    return T_tcp_to_grasp, T_link6_to_grasp, np.linalg.inv(T_link6_to_grasp)


# The Fin-Ray grasp point (the stations' gripper), for callers without a VRTeleop.
_T_TCP_TO_GRASP, _T_LINK6_TO_GRASP, _T_GRASP_TO_LINK6 = grasp_point_transforms("finray")


def vr_to_target_pose(
    T_hand: np.ndarray,
    T_hand_anchor: np.ndarray,
    T_grasp_anchor: np.ndarray,
    T_current: np.ndarray,
    scale: float = 1.0,
) -> np.ndarray:
    """Convert a held VR controller into a target grasp-point pose.

    The grasp point (``grasp_point_transforms``) moves as the hand has moved since the
    grip closed: shifted by the hand's translation times ``scale``, and turned
    by the hand's rotation about its own position, both in the arm base frame.
    The target is then kept within ``_VR_MAX_LEAD_M`` / ``_VR_MAX_LEAD_RAD`` of
    ``T_current``.

    Args:
        T_hand:          4×4 controller pose now, in the arm base frame.
        T_hand_anchor:   4×4 controller pose when the grip closed.
        T_grasp_anchor:  4×4 grasp-point pose when the grip closed.
        T_current:       4×4 current grasp-point pose.
        scale:           Grasp-point meters per meter of hand motion.

    Returns:
        4×4 target grasp-point pose.
    """
    T_target = T_grasp_anchor.copy()
    T_target[:3, 3] += scale * (T_hand[:3, 3] - T_hand_anchor[:3, 3])
    T_target[:3, :3] = T_hand[:3, :3] @ T_hand_anchor[:3, :3].T @ T_grasp_anchor[:3, :3]

    offset = T_target[:3, 3] - T_current[:3, 3]
    distance = np.linalg.norm(offset)
    if distance > _VR_MAX_LEAD_M:
        T_target[:3, 3] = T_current[:3, 3] + offset * (_VR_MAX_LEAD_M / distance)
    turn = Rotation.from_matrix(T_target[:3, :3] @ T_current[:3, :3].T).as_rotvec()
    angle = np.linalg.norm(turn)
    if angle > _VR_MAX_LEAD_RAD:
        T_target[:3, :3] = (
            Rotation.from_rotvec(turn * (_VR_MAX_LEAD_RAD / angle)).as_matrix()
            @ T_current[:3, :3]
        )
    return T_target


def _fk_grasp(
    pk_robot,
    link6_idx: int,
    q: np.ndarray,
    T_link6_to_grasp: np.ndarray = _T_LINK6_TO_GRASP,
) -> np.ndarray:
    """FK of the VR grasp point: link_6 pose × fixed offset → 4×4 matrix.

    Its JAX ops compile on first use, like the IK step: ``VRInterface.open()``
    calls it once before the arms start.
    """
    poses = pk_robot.forward_kinematics(jnp.asarray(q))
    T_link6 = np.array(jaxlie.SE3(poses[link6_idx]).as_matrix())
    return T_link6 @ T_link6_to_grasp


def _load_right_base_from_left_base() -> np.ndarray:
    """The calibrated transform that maps left-arm-base points into the right arm base.

    calibration_results.json stores it as ``right_base_to_left_base`` (despite
    the name; see raiden.calibration.base_frame).

    Raises:
        RuntimeError: the file or its bimanual transform is missing.
    """
    from raiden._config import CALIBRATION_FILE
    from raiden.calibration.base_frame import to_runtime

    path = CALIBRATION_FILE
    try:
        with open(path) as f:
            calibration = to_runtime(json.load(f))
        matrix = calibration["bimanual_transform"]["right_base_to_left_base"]
    except (OSError, KeyError, TypeError, ValueError) as e:
        raise RuntimeError(
            f"Bimanual VR teleop needs the arms' bimanual transform from {path} "
            f"({e!r}); calibrate the station, or use --arms single"
        ) from e
    return np.array(matrix, dtype=np.float64)


class VRTeleop:
    """VR end-effector pose teleop of one ``RobotController``'s followers."""

    def __init__(
        self, robot_controller: "RobotController", gripper: Optional[str] = None
    ):
        """``gripper``: whose grasp point the hand moves (None = the station's,
        ``raiden._config.gripper()``); see ``grasp_point_transforms``."""
        self._rc = robot_controller
        _, self._T_link6_to_grasp, self._T_grasp_to_link6 = grasp_point_transforms(
            gripper
        )
        robot_controller.register_teleop_driver(self)

    def attach(self, source: "VRSource", ik: Optional[tuple] = None) -> None:
        """Attach a VR source's hand controllers for EE pose teleop.

        Controller poses arrive in the station frame (the left arm base). The
        right arm follows its controller in its own base through the
        calibration's bimanual transform, so bimanual VR teleop needs a
        calibrated station; the left arm alone needs none.

        Args:
            source: An open ``raiden.control.vr.VRSource``. The caller owns it; it
                    stays open across episodes. ``emergency_stop()`` closes it,
                    since it ends the process before the caller can.
            ik:     ``_setup_pyroki(dt)``'s result, compiled before the arms
                    started (see ``VRInterface.open()``); both arms use it.
                    None leaves each arm's loop to compile its own.
        """
        T_base_from_station = {"left": np.eye(4)}
        if self._rc.follower_r is not None:
            T_base_from_station["right"] = _load_right_base_from_left_base()
        self._vr_source = source
        self._vr_T_base_from_station = T_base_from_station
        if ik is not None:
            self._prewarmed_ik = {"right": ik, "left": ik}
        print("  ✓ VR controllers attached")

    def start(self, scale: float = 1.0, dt: float = 0.01) -> None:
        """Start VR end-effector pose teleop threads.

        Holding a controller's grip clutches its arm: the grasp point follows
        the hand's motion since the grip closed. Releasing the grip leaves the
        arm where it is, so the operator can move the hand back and grip again.
        Differential IK maps each target pose to joint angles, as in SpaceMouse
        teleop.

        Args:
            scale:  Grasp-point meters per meter of hand motion (rotation is 1:1).
            dt:     Control loop period in seconds (default 100 Hz).
        """
        if not hasattr(self, "_vr_source"):
            raise RuntimeError("Call attach() before start().")
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError(f"The VR scale must be positive, got {scale}")

        self._vr_shutdown = threading.Event()
        self._vr_threads: list = []
        for side, follower in [
            ("right", self._rc.follower_r),
            ("left", self._rc.follower_l),
        ]:
            if follower is None:
                continue
            t = threading.Thread(
                target=self._loop,
                args=(side, scale, dt),
                name=f"vr-{side}",
                daemon=True,
            )
            t.start()
            self._vr_threads.append(t)

        print("✓ VR teleop active")

    def stop(self) -> None:
        """Stop VR teleop threads."""
        if hasattr(self, "_vr_shutdown"):
            self._vr_shutdown.set()
            if hasattr(self, "_vr_threads"):
                for t in self._vr_threads:
                    t.join(timeout=1.0)
                self._vr_threads.clear()

    def _loop(self, side: str, scale: float, dt: float) -> None:
        """Clutched pose following + J-PARSE IK + command loop for one arm.

        While the controller's grip is held, the grasp point tracks
        ``vr_to_target_pose()`` from where the hand and the grasp point were
        when the grip closed. A released grip or an untracked controller holds
        the arm; gripping again starts from wherever the hand is then, so the
        arm never jumps to the hand.

        IK, the virtual arm state and the soft pause work as in
        ``_spacemouse_control_loop()``. While following, the virtual arm also
        stays within ``_VR_MAX_JOINT_LEAD`` of the measured joints.

        Gripper: while the grip is held, the trigger sets it (released → open
        1.0, pulled → closed 0.0), approached at ``_VR_GRIPPER_SPEED``. A
        released grip holds the gripper along with the arm.
        """
        follower = self._rc.follower_r if side == "right" else self._rc.follower_l
        T_base_from_station = self._vr_T_base_from_station[side]

        prewarmed = getattr(self, "_prewarmed_ik", {}).get(side)
        if prewarmed is not None:
            pk_robot, link6_idx, step_jit = prewarmed
        else:
            print(f"  [VR {side}] Setting up J-PARSE IK (JIT warmup)...", flush=True)
            pk_robot, link6_idx, step_jit = _setup_pyroki(dt)
            print(f"  [VR {side}] IK ready.", flush=True)

        _home_cfg = np.zeros(6, dtype=np.float64)

        def _ik_step(q: np.ndarray, T_target_grasp: np.ndarray) -> np.ndarray:
            """One J-PARSE step: grasp-point target → new joint config."""
            T_target_link6 = T_target_grasp @ self._T_grasp_to_link6
            target_pos = T_target_link6[:3, 3]
            xyzw = Rotation.from_matrix(T_target_link6[:3, :3]).as_quat()
            target_wxyz = np.array([xyzw[3], xyzw[0], xyzw[1], xyzw[2]])
            q_new, _ = step_jit(
                robot=pk_robot,
                cfg=q.astype(np.float64),
                target_link_index=link6_idx,
                target_position=target_pos,
                target_wxyz=target_wxyz,
                method="jparse",
                dt=dt,
                home_cfg=_home_cfg,
            )
            q_new = np.asarray(q_new)
            # A hand pose can be any 4×4 the source sends: if a degenerate
            # target makes the step non-finite, stay put rather than command it.
            return q_new if np.isfinite(q_new).all() else q

        hold_pos: Optional[np.ndarray] = None
        was_paused = False
        # (controller pose, grasp-point pose) in the arm base when the grip
        # closed; None while the arm is not following.
        anchor: Optional[Tuple[np.ndarray, np.ndarray]] = None
        T_hand_last: Optional[np.ndarray] = None

        # Virtual arm state, seeded once from the robot and then advanced by
        # the IK, as in the SpaceMouse loop. Pyroki/URDF joint order is
        # reversed vs i2rt/MuJoCo order.
        q_full_init = follower.get_joint_pos()
        q_arm = q_full_init[:6][::-1].copy()  # MuJoCo→pyroki
        gripper = q_full_init[6]

        while not self._vr_shutdown.is_set():
            try:
                loop_start = time.monotonic()

                # --- soft pause (footpedal e-stop) ---
                now_paused = time.monotonic() < self._rc._pause_until
                if now_paused:
                    if not was_paused:
                        hold_pos = follower.get_joint_pos().copy()
                        # Keep the commanded gripper so a held object stays
                        # gripped (see _spacemouse_control_loop()).
                        hold_pos[6] = gripper
                        was_paused = True
                    follower.command_joint_pos(hold_pos)
                    time.sleep(dt)
                    continue

                if self._rc._session_estop_event.is_set():
                    break

                if was_paused:
                    # Re-sync the virtual arm to the robot and drop the clutch:
                    # following resumes from where the arm stopped.
                    q_full_resync = follower.get_joint_pos()
                    q_arm = q_full_resync[:6][::-1].copy()  # MuJoCo→pyroki
                    anchor = None
                was_paused = False

                # --- read the controller ---
                hand = self._vr_source.read(side)
                following = (
                    hand is not None
                    and hand.grip
                    and np.shape(hand.pose) == (4, 4)
                    and np.isfinite(hand.pose).all()
                )
                if not following:
                    anchor = None  # released or not tracked: arm and gripper hold

                # --- clutched target pose ---
                if following:
                    T_hand = T_base_from_station @ np.asarray(hand.pose, dtype=float)
                    if anchor is not None and T_hand_last is not None:
                        step = np.linalg.norm(T_hand[:3, 3] - T_hand_last[:3, 3])
                        turn = Rotation.from_matrix(
                            T_hand[:3, :3] @ T_hand_last[:3, :3].T
                        ).magnitude()
                        if step > _VR_MAX_HAND_STEP_M or turn > _VR_MAX_HAND_STEP_RAD:
                            anchor = None  # a tracking snap: re-anchor, don't chase
                    T_hand_last = T_hand
                    q_measured = follower.get_joint_pos()[:6][::-1]  # MuJoCo→pyroki
                    q_arm = np.clip(
                        q_arm,
                        q_measured - _VR_MAX_JOINT_LEAD,
                        q_measured + _VR_MAX_JOINT_LEAD,
                    )
                    T_current = _fk_grasp(
                        pk_robot, link6_idx, q_arm, self._T_link6_to_grasp
                    )
                    if anchor is None:
                        anchor = (T_hand, T_current)  # the grip closed here
                    T_target = vr_to_target_pose(
                        T_hand, anchor[0], anchor[1], T_current, scale
                    )

                    # --- J-PARSE velocity IK ---
                    q_arm = _ik_step(q_arm, T_target)

                # --- gripper trigger ---
                # Virtual state like q_arm, as in the SpaceMouse loop: holding
                # the trigger keeps commanding a closed gripper, which keeps
                # the grip force on a held object.
                if following and np.isfinite(hand.trigger):
                    gripper_target = 1.0 - float(np.clip(hand.trigger, 0.0, 1.0))
                    step = _VR_GRIPPER_SPEED * dt
                    gripper += float(np.clip(gripper_target - gripper, -step, step))

                cmd = np.append(q_arm[::-1], gripper)  # pyroki→MuJoCo
                follower.command_joint_pos(cmd)
                self._rc._last_commanded_pos[side] = cmd.copy()

                # --- pace to dt ---
                elapsed = time.monotonic() - loop_start
                remaining = dt - elapsed
                if remaining > 0:
                    time.sleep(remaining)

            except Exception as e:
                print(f"  VR {side} loop error: {e}")
                time.sleep(dt)

    def on_emergency_stop(self) -> None:
        """Close the VR source: the e-stop ends the process before the
        interface can (the Quest gets its sleep back)."""
        vr_source = getattr(self, "_vr_source", None)
        if vr_source is not None:
            vr_source.close()
