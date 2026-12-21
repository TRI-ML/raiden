"""Modular robot controller for YAM bimanual robot system"""

import os
import subprocess
import threading
import time
from typing import TYPE_CHECKING, Callable, Dict, Optional, Tuple

if TYPE_CHECKING:
    from raiden.robot.footpedal import FootPedal

import jax
import jax.numpy as jnp
import jaxlie
import numpy as np
import pyroki as pk
import yourdfpy
from scipy.spatial.transform import Rotation

from i2rt.motor_drivers.can_interface import CanInterface
from i2rt.robots.motor_chain_robot import MotorChainRobot
from i2rt.robots.robot import Robot
from i2rt.robots.utils import GripperType

from raiden import robot_models
from raiden.robot._jparse import jparse_step
from raiden.robot.footpedal import try_open_footpedal

# Patch CanInterface to store self.channel, which PassiveEncoderReader needs
# but CanInterface never set it (DMChainCanInterface does, but not CanInterface).
_orig_can_interface_init = CanInterface.__init__


def _patched_can_interface_init(self, channel="PCAN_USBBUS1", *args, **kwargs):
    _orig_can_interface_init(self, channel, *args, **kwargs)
    if not hasattr(self, "channel"):
        self.channel = channel


CanInterface.__init__ = _patched_can_interface_init

# Export for convenience
__all__ = [
    "Robot",
    "YAMLeaderRobot",
    "RobotController",
    "smooth_move_joints",
    "FOLLOWER_HOME_POS",
    "LEADER_HOME_POS",
]

# Default home positions
FOLLOWER_HOME_POS = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])  # 6 joints + gripper
LEADER_HOME_POS = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])  # 6 joints only

# Follower PD gains — explicitly defined so recording, replay, and serving all
# use identical control parameters regardless of i2rt defaults.
# Arm joints (6): kp from _ARM_HW_CONFIGS[ArmType.YAM].kp, kd from .kd
# Gripper (1):    from GripperType.LINEAR_4310.get_motor_kp_kd()
FOLLOWER_KP = np.array([80.0, 80.0, 80.0, 40.0, 10.0, 10.0, 20.0])
FOLLOWER_KD = np.array([5.0, 5.0, 5.0, 1.5, 1.5, 1.5, 0.5])

# Gripper command speed for SpaceMouse teleop (normalized [0,1] units per second).
# Full stroke (71 mm) closes/opens in 1/_GRIPPER_SPEED seconds.
_GRIPPER_SPEED = 1.0

# Gripper closing safety margin in normalized [0,1] gripper space (6 mm of the 71 mm stroke). raiden's own SpaceMouse
# teleop no longer uses it (#38), but yam-robot's SpaceMouse takeover (yam_robot.intervention.spacemouse_stepper)
# imports it from here, so a station whose raiden lacks it cannot load the intervention package.
_GRIPPER_SAFETY_THRESHOLD = 6.0 / 71.0

# Full-close snap for the HG-DAgger takeover path, in normalized [0,1] gripper
# space (0 = closed, 1 = open).  The leader trigger's physical throw saturates a
# few percent short of the passive encoder's hardcoded range, so a full squeeze
# only drives the gripper command down to ~0.04 instead of 0.0 and the follower
# never fully closes — it holds a visible gap and drops small parts.  Snap a
# nearly-bottomed trigger to a complete close so a takeover can command a full
# grasp.  Applied only in _grip_clutch (the takeover path), NOT in the shared
# leader read, so `rd teleop` / `rd record` behaviour is unchanged.
_GRIP_FULL_CLOSE_SNAP = 0.05

# ---------------------------------------------------------------------------
# Pyroki / J-PARSE IK helpers
# ---------------------------------------------------------------------------

_YAM_URDF_PATH = robot_models.arm_urdf()
_YAM_ASSETS_DIR = robot_models.arm_mesh_dir()

# Fixed transform from link_6 origin to tcp_site (from yam_4310_linear.xml).
# tcp_site pos in link_6 frame: [0, 0, 0]  (at link_6 origin)
# tcp_site rot in link_6 frame: MuJoCo quat [w=1, x=0, y=0, z=-1] (unnorm)
#   → normalized [1/√2, 0, 0, -1/√2]  →  R = [[0,1,0],[-1,0,0],[0,0,1]]
_T_LINK6_TO_TCP: np.ndarray = np.array(
    [
        [0.0, 1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)

# Inverse: pure rotation so inverse = R^T, t stays zero
_T_TCP_TO_LINK6: np.ndarray = np.array(
    [
        [0.0, -1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)


# JIT-compiled jparse_step — compiled once and shared across both arm threads.
_jparse_step_jit = None


def _get_jparse_step_jit():
    """Return (and lazily create) the JIT-compiled jparse_step."""
    global _jparse_step_jit
    if _jparse_step_jit is None:
        _jparse_step_jit = jax.jit(jparse_step, static_argnames=("method",))
    return _jparse_step_jit


def _load_yam_urdf():
    """Load the YAM URDF via yourdfpy, resolving package:// asset paths."""

    def _pkg_handler(fname, dir=None):  # noqa: A002
        if isinstance(fname, str) and fname.startswith("package://assets/"):
            return fname.replace("package://assets/", _YAM_ASSETS_DIR + "/")
        return fname

    return yourdfpy.URDF.load(
        _YAM_URDF_PATH,
        filename_handler=_pkg_handler,
        load_meshes=False,
        load_collision_meshes=True,
    )


def _setup_pyroki(dt: float):
    """Load YAM robot with pyroki, JIT-compile jparse_step, and run warmup.

    Args:
        dt: Control loop period in seconds.

    Returns:
        (pk_robot, link6_idx, step_jit) where step_jit is the JIT-compiled
        IK step function ready for real-time calls.
    """
    urdf = _load_yam_urdf()
    pk_robot = pk.Robot.from_urdf(urdf)
    link6_idx = list(pk_robot.links.names).index("link_6")

    step_jit = jax.jit(jparse_step, static_argnames=("method",))

    # Warmup: force JIT compilation before the control loop starts so the
    # first real command is not delayed by tracing (takes ~2–5 s once).
    _dummy = np.zeros(6, dtype=np.float64)
    result, _ = step_jit(
        robot=pk_robot,
        cfg=_dummy,
        target_link_index=link6_idx,
        target_position=np.zeros(3, dtype=np.float64),
        target_wxyz=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        method="jparse",
        dt=dt,
        home_cfg=_dummy,
    )
    jax.block_until_ready(result)

    return pk_robot, link6_idx, step_jit


class YAMLeaderRobot:
    """Wrapper for leader robot with teaching handle"""

    def __init__(self, robot: MotorChainRobot):
        self._robot = robot
        self._motor_chain = robot.motor_chain

    def get_info(self) -> Tuple[np.ndarray, np.ndarray]:
        """Get joint positions with gripper and button state"""
        qpos = self._robot.get_observations()["joint_pos"]
        encoder_obs = self._motor_chain.get_same_bus_device_states()
        time.sleep(0.01)
        gripper_cmd = 1 - encoder_obs[0].position
        qpos_with_gripper = np.concatenate([qpos, [gripper_cmd]])
        return qpos_with_gripper, encoder_obs[0].io_inputs

    def get_encoder_io(self, encoder_idx: int) -> np.ndarray:
        """Get io_inputs for the encoder at *encoder_idx*."""
        encoder_obs = self._motor_chain.get_same_bus_device_states()
        return encoder_obs[encoder_idx].io_inputs

    def get_joint_pos(self) -> np.ndarray:
        """Get joint positions (6 DoF)"""
        return self._robot.get_joint_pos()

    def command_joint_pos(self, joint_pos: np.ndarray) -> None:
        """Command joint positions (6 DoF only, no gripper)"""
        assert joint_pos.shape[0] == 6
        self._robot.command_joint_pos(joint_pos)

    def update_kp_kd(self, kp: np.ndarray, kd: np.ndarray) -> None:
        """Update PD gains"""
        self._robot.update_kp_kd(kp, kd)

    def zero_torque_mode(self) -> None:
        """Make the leader truly passive (free to backdrive by hand).

        Delegates to the i2rt ``MotorChainRobot.zero_torque_mode()``, which
        writes the *command* path (``_commands.kp/kd = 0``) — not just the
        ``_kp/_kd`` gains that ``update_kp_kd`` mutates.  This matters: after a
        home move the leader's non-zero gains are latched into the command path,
        and the HG-DAgger loop never re-commands the leader, so a bare
        ``update_kp_kd(0, 0)`` would never reach the motors and the leader would
        stay PD-held at its last target (feels locked).  ``zero_torque_mode``
        genuinely relaxes it.  Re-arm afterwards with ``update_kp_kd`` followed
        by a ``command_joint_pos`` (which re-stamps the gains into the command
        path).
        """
        self._robot.zero_torque_mode()


def smooth_move_joints(
    robot: Robot,
    target_joint_positions: np.ndarray,
    start_joint_positions: Optional[np.ndarray] = None,
    time_interval_s: float = 5.0,
    steps: int = 200,
    stop_event: Optional[threading.Event] = None,
) -> None:
    """Move the robot to target joint positions with smooth interpolation.

    Args:
        start_joint_positions: Starting configuration for the interpolation.
            Pass the previous *commanded* target (not the measured position) so
            the trajectory matches what was executed during data collection.
            Falls back to ``robot.get_joint_pos()`` when ``None`` (e.g. first step).
    """
    if start_joint_positions is not None:
        current_pos = np.asarray(start_joint_positions, dtype=np.float64)
    else:
        current_pos = robot.get_joint_pos()
    assert len(current_pos) == len(target_joint_positions)

    for i in range(steps + 1):
        if stop_event is not None and stop_event.is_set():
            return
        alpha = i / steps
        target_pos = (1 - alpha) * current_pos + alpha * target_joint_positions
        robot.command_joint_pos(target_pos)
        if i < steps:
            time.sleep(time_interval_s / steps)


# ---------------------------------------------------------------------------
# HG-DAgger joint-delta takeover (pure numpy, no hardware coupling)
# ---------------------------------------------------------------------------


def _grip_clutch(
    trigger: float, f0_grip: float, l0_grip: float, engaged: bool
) -> Tuple[float, bool]:
    """Bumpless absolute gripper for the unmotorized takeover trigger.

    The leader gripper trigger has no motor, so unlike the 6 arm joints it can't
    be shadowed onto the follower during policy mode — at takeover it sits
    wherever the operator's hand left it, uncorrelated with the policy's gripper.
    A relative/delta map then saturates: with the trigger parked at an end of its
    travel the operator loses authority in one direction (e.g. trigger parked at
    0 with grip=1 → can never close).  Instead HOLD the policy's gripper
    (``f0_grip``) until the passive trigger crosses it, then track the trigger
    ABSOLUTELY (full 0–1 range) from there: no jump at takeover, never moves the
    gripper in an unintended direction, and ``engaged`` latches True so a later
    trigger reversal stays in absolute control.  Returns ``(cmd, engaged)``.

    All values are in normalized gripper space: **0 = closed, 1 = open**.
    """
    # Recover the last few percent of squeeze the trigger cannot physically
    # reach, so a takeover can still command a full grasp.
    if trigger <= _GRIP_FULL_CLOSE_SNAP:
        trigger = 0.0
    if not engaged and (
        np.sign(l0_grip - f0_grip) == 0
        or np.sign(trigger - f0_grip) != np.sign(l0_grip - f0_grip)
    ):
        engaged = True
    cmd = trigger if engaged else f0_grip
    return float(np.clip(cmd, 0.0, 1.0)), engaged


def joint_delta_takeover(
    leader_now: Dict[str, Optional[np.ndarray]],
    q0: Tuple[
        Optional[np.ndarray],
        Optional[np.ndarray],
        Optional[np.ndarray],
        Optional[np.ndarray],
    ],
    dof: int = 7,
    grip_engaged: Optional[Dict[str, bool]] = None,
) -> np.ndarray:
    """Joint-space delta takeover command (HG-DAgger).

    The leader and follower are kinematically identical YAM arms, so an operator
    grabbing the leader can drive the follower by the leader's motion relative to
    the moment of takeover — no FK/IK needed::

        action = follower_q0 + (leader_now - leader_q0)        # per arm

    The caller syncs the leader to the follower at takeover and captures
    ``leader_q0`` from the SAME snapshot used for the first ``leader_now``, so the
    arm term reduces to absolute mirroring while staying seam-free by
    construction (the edge delta is exactly zero).  The gripper uses a bumpless
    clutch (:func:`_grip_clutch`) instead of a delta.

    Arm ordering (TRI convention, LEFT-then-RIGHT — differs from the YAM source
    which packed RIGHT-then-LEFT).  This keeps the returned command consistent
    with ``_ee_pose_to_joint_cmd`` and ``_smooth_command`` on the TRI server, so
    the inference loop can command ``action[:dof]`` → left follower and
    ``action[dof:]`` → right follower for BOTH teleop and policy actions:

    Args:
        leader_now: ``{"q7_l": (7,) | None, "q7_r": (7,) | None}`` — current
            leader poses (6 joints + gripper), as read by the input thread.
        q0: ``(follower_q0_l, follower_q0_r, leader_q0_l, leader_q0_r)`` — the
            measured follower poses and leader poses snapshotted at the takeover
            edge.  Each is ``(7,)`` or ``None`` (arm absent).
        dof: joints per arm (default 7 = 6 revolute + 1 gripper).
        grip_engaged: ``{"l": bool, "r": bool}`` clutch latch, owned + reset by
            the caller at each takeover edge (see :func:`_grip_clutch`).  ``None``
            allocates a transient, non-latching dict.

    Returns:
        ``(2*dof,)`` float32 command ``[left(7), right(7)]``.  On the takeover
        edge (``leader_now == leader_q0``) this equals ``follower_q0`` exactly
        (zero delta — no seam jump), and the gripper holds the takeover grip.  An
        un-grabbed arm (no leader read) also holds its grip at ``follower_q0``.
    """
    f0_l, f0_r, l0_l, l0_r = q0
    if grip_engaged is None:  # caller normally owns + persists this across the takeover
        grip_engaged = {"l": False, "r": False}
    action = np.zeros(dof * 2, dtype=np.float32)

    ll = leader_now.get("q7_l")
    if ll is not None and f0_l is not None and l0_l is not None:
        ll = np.asarray(ll, dtype=np.float64)
        l0_l = np.asarray(l0_l, dtype=np.float64)
        action[:6] = f0_l[:6] + (ll[:6] - l0_l[:6])
        action[6], grip_engaged["l"] = _grip_clutch(
            ll[6], float(f0_l[6]), float(l0_l[6]), grip_engaged["l"]
        )
    elif f0_l is not None:
        action[:dof] = f0_l

    lr = leader_now.get("q7_r")
    if lr is not None and f0_r is not None and l0_r is not None:
        lr = np.asarray(lr, dtype=np.float64)
        l0_r = np.asarray(l0_r, dtype=np.float64)
        action[dof : dof + 6] = f0_r[:6] + (lr[:6] - l0_r[:6])
        action[dof + 6], grip_engaged["r"] = _grip_clutch(
            lr[6], float(f0_r[6]), float(l0_r[6]), grip_engaged["r"]
        )
    elif f0_r is not None:
        action[dof : dof * 2] = f0_r

    return action


def list_can_interfaces() -> list[str]:
    """Return all CAN interface names visible to the OS."""
    result = subprocess.run(
        ["ip", "-o", "link", "show"],
        capture_output=True,
        text=True,
        check=False,
    )
    interfaces = []
    for line in result.stdout.splitlines():
        # Each line: "<index>: <name>: ..."
        parts = line.split(":")
        if len(parts) >= 2:
            name = parts[1].strip().split("@")[0]  # strip e.g. "can0@..."
            if name.startswith("can"):
                interfaces.append(name)
    return interfaces


def reset_can_interface(interface: str, bitrate: int = 1000000) -> bool:
    """Bring a CAN interface down then back up at the given bitrate.

    Returns True on success, False on failure.
    """
    sudo = [] if os.geteuid() == 0 else ["sudo"]
    for args in [
        sudo + ["ip", "link", "set", interface, "down"],
        sudo
        + [
            "ip",
            "link",
            "set",
            interface,
            "up",
            "type",
            "can",
            "bitrate",
            str(bitrate),
        ],
    ]:
        result = subprocess.run(args, capture_output=True, text=True, check=False)
        if result.returncode != 0:
            print(f"  ✗ {' '.join(args)}")
            if result.stderr:
                print(f"    {result.stderr.strip()}")
            return False
    return True


def check_can_interface(interface: str) -> bool:
    """Check if a CAN interface exists and is available"""
    try:
        result = subprocess.run(
            ["ip", "link", "show", interface],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode != 0:
            return False

        if "state UP" in result.stdout or "state UNKNOWN" in result.stdout:
            return True
        else:
            print(f"Warning: CAN interface {interface} exists but is not UP")
            return False

    except Exception as e:
        print(f"Error checking CAN interface {interface}: {e}")
        return False


def spacemouse_to_target_pose(
    state,
    T_current: np.ndarray,
    vel_scale: float,
    rot_scale: float,
    invert_rotation: bool = False,
) -> np.ndarray:
    """Convert a SpaceMouse state into a target EE pose.

    Translation and rotation are both applied in the world (Cartesian) frame.
    Axis mapping (tuned in test_spacemouse_sim.py):

        SpaceMouse y  →  world +x
        SpaceMouse x  →  world −y
        SpaceMouse z  →  world +z
        roll/pitch/yaw → world-frame roll/pitch/yaw

    Args:
        state:            pyspacemouse state object (has .x .y .z .roll .pitch .yaw).
        T_current:        4×4 current EE pose in the arm base frame.
        vel_scale:        Max translational speed in m/s at full deflection.
        rot_scale:        Max rotational speed in rad/s at full deflection.
        invert_rotation:  If True, negate all rotation axes.

    Returns:
        4×4 target EE pose.
    """
    # rot_sign = -1 if invert_rotation else 1

    dx = state.y * vel_scale
    dy = -state.x * vel_scale
    dz = state.z * vel_scale
    drx = state.roll * rot_scale
    dry = state.pitch * rot_scale
    drz = -state.yaw * rot_scale

    T_target = T_current.copy()
    T_target[:3, 3] += [dx, dy, dz]
    T_target[:3, :3] = (
        Rotation.from_euler("xyz", [drx, dry, drz]).as_matrix() @ T_current[:3, :3]
    )
    return T_target


class SpaceMouseStepper:
    """Stateless-per-call SpaceMouse→follower-joint stepper for operator takeover loops.

    The existing ``RobotController.start_spacemouse_teleop`` /
    ``_spacemouse_control_loop`` drive the followers from their OWN threads,
    which would be a second writer on the follower CAN bus if used inside the
    HG-DAgger inference loop (whose single main loop already commands the
    followers).  This helper mirrors that loop's math but does NOT command the
    robot: it opens the SpaceMice + a reader thread per device, owns the
    per-arm virtual joint state, and exposes ``step(side, gripper_actual)``
    returning a 7-DOF ``[6 arm joints, gripper]`` command for the caller's
    single main loop to send.  It reuses the same pyroki/J-PARSE IK and axis
    mapping (``spacemouse_to_target_pose``) as the native teleop loop, so arm
    motion matches `rd record --control spacemouse`.  The gripper buttons differ:
    each tick steps the command from the MEASURED gripper position by
    ``0.9 * _GRIPPER_SAFETY_THRESHOLD``; the native loop integrates a virtual
    gripper state instead.

    Lifecycle: ``open(path_r, path_l)`` → ``seed(side, q_full)`` once per arm at
    takeover → ``step(...)`` each control tick → ``close()`` on teardown.
    """

    def __init__(
        self,
        follower_r,
        follower_l,
        vel_scale: float = 0.05,
        rot_scale: float = 0.5,
        dt: float = 0.01,
        invert_rotation: bool = False,
    ) -> None:
        self.follower_r = follower_r
        self.follower_l = follower_l
        self._vel_scale = vel_scale
        self._rot_scale = rot_scale
        self._dt = dt
        self._invert_rotation = invert_rotation
        self._devices: dict = {}
        self._states: dict = {"right": None, "left": None}
        self._state_lock = threading.Lock()
        self._shutdown = threading.Event()
        self._threads: list = []
        # Per-arm virtual joint state (pyroki order), seeded at takeover and
        # integrated by the IK each step — matches _spacemouse_control_loop so
        # the rotation frame does not drift from servo lag.
        self._q_arm: dict = {"right": None, "left": None}
        # Prewarmed IK per side: (pk_robot, link6_idx, step_jit).
        self._ik: dict = {}

    def open(self, path_r: str, path_l: str) -> None:
        """Open the SpaceMice, start reader threads, and prewarm IK."""
        # Same opener as RobotController.start_spacemouse_teleop: accepts a
        # Linux hidraw file or a macOS hidapi registry path.
        from .spacemouse import open_spacemouse

        if self.follower_r is not None:
            self._devices["right"] = open_spacemouse(path_r)
            print(f"  ✓ SpaceMouse R ({path_r})")
        if self.follower_l is not None:
            self._devices["left"] = open_spacemouse(path_l)
            print(f"  ✓ SpaceMouse L ({path_l})")
        for side, device in self._devices.items():

            def _reader(s=side, d=device) -> None:
                while not self._shutdown.is_set():
                    try:
                        st = d.read()
                    except Exception:
                        continue
                    with self._state_lock:
                        self._states[s] = st

            t = threading.Thread(
                target=_reader, name=f"sm-infer-reader-{side}", daemon=True
            )
            t.start()
            self._threads.append(t)
        # Prewarm the JIT IK for each arm (blocks ~2-5s once) so the first
        # takeover step is not delayed by JAX tracing.
        for side in self._devices:
            self._ik[side] = _setup_pyroki(self._dt)

    def seed(self, side: str, q_full: np.ndarray) -> None:
        """Seed the virtual arm state from the real follower pose (at takeover)."""
        self._q_arm[side] = np.asarray(q_full)[:6][::-1].copy()  # MuJoCo→pyroki

    def step(self, side: str, gripper_actual: float) -> Optional[np.ndarray]:
        """One IK step → 7-DOF ``[6 arm joints, gripper]`` (MuJoCo order).

        Returns None if the device has produced no state yet (caller should
        hold the current pose).  Does NOT command the robot.
        """
        pk_robot, link6_idx, step_jit = self._ik[side]
        with self._state_lock:
            state = self._states.get(side)
        if state is None or self._q_arm[side] is None:
            return None
        q_arm = self._q_arm[side]

        poses = pk_robot.forward_kinematics(jnp.asarray(q_arm))
        T_link6 = np.array(jaxlie.SE3(poses[link6_idx]).as_matrix())
        T_current = T_link6 @ _T_LINK6_TO_TCP
        T_target = spacemouse_to_target_pose(
            state, T_current, self._vel_scale, self._rot_scale, self._invert_rotation
        )
        T_target_link6 = T_target @ _T_TCP_TO_LINK6
        target_pos = T_target_link6[:3, 3]
        xyzw = Rotation.from_matrix(T_target_link6[:3, :3]).as_quat()
        target_wxyz = np.array([xyzw[3], xyzw[0], xyzw[1], xyzw[2]])
        q_new, _ = step_jit(
            robot=pk_robot,
            cfg=q_arm.astype(np.float64),
            target_link_index=link6_idx,
            target_position=target_pos,
            target_wxyz=target_wxyz,
            method="jparse",
            dt=self._dt,
            home_cfg=np.zeros(6, dtype=np.float64),
        )
        q_arm = np.asarray(q_new)
        self._q_arm[side] = q_arm

        gripper = gripper_actual
        buttons = getattr(state, "buttons", [])
        if len(buttons) > 0 and buttons[0]:
            gripper = max(0.0, gripper_actual - 0.9 * _GRIPPER_SAFETY_THRESHOLD)
        elif len(buttons) > 1 and buttons[1]:
            gripper = min(1.0, gripper_actual + 0.9 * _GRIPPER_SAFETY_THRESHOLD)
        return np.append(q_arm[::-1], gripper)  # pyroki→MuJoCo

    def poll_button(self, side: str, index: int) -> bool:
        """Read a SpaceMouse puck button (unused by the footpedal trigger path)."""
        with self._state_lock:
            state = self._states.get(side)
        buttons = getattr(state, "buttons", []) if state is not None else []
        return bool(len(buttons) > index and buttons[index])

    def close(self) -> None:
        """Stop reader threads and release the devices."""
        self._shutdown.set()
        for t in self._threads:
            t.join(timeout=1.0)
        self._threads.clear()


def compile_teleop_ik(sides=("right", "left"), dt: float = 0.01) -> dict:
    """``_setup_pyroki(dt)`` for each arm in ``sides``, in parallel threads.

    Returns ``{side: (pk_robot, link6_idx, step_jit)}``. Needs no robot, so a teleop interface
    can compile in ``open()``, before any arm's motor threads start (TRI-ML/raiden#5).
    """
    out: dict = {}
    errors: dict = {}
    lock = threading.Lock()

    def _warm(side: str) -> None:
        try:
            result = _setup_pyroki(dt)
            with lock:
                out[side] = result
        except Exception as exc:
            with lock:
                errors[side] = exc

    threads = [threading.Thread(target=_warm, args=(s,), daemon=True) for s in sides]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise RuntimeError(f"SpaceMouse IK warmup failed: {errors}")
    return out


class RobotController:
    """Manages YAM robot initialization, state access, and termination"""

    def __init__(
        self,
        use_right_leader: bool = True,
        use_left_leader: bool = True,
        use_right_follower: bool = True,
        use_left_follower: bool = True,
    ):
        """Initialize robot controller

        Args:
            use_right_leader: Initialize right leader arm
            use_left_leader: Initialize left leader arm
            use_right_follower: Initialize right follower arm
            use_left_follower: Initialize left follower arm
        """
        self.use_right_leader = use_right_leader
        self.use_left_leader = use_left_leader
        self.use_right_follower = use_right_follower
        self.use_left_follower = use_left_follower

        # Robot references
        self.leader_r: Optional[YAMLeaderRobot] = None
        self.leader_l: Optional[YAMLeaderRobot] = None
        self.follower_r: Optional[Robot] = None
        self.follower_l: Optional[Robot] = None

        # Track button state for edge detection (button index 0)
        self.last_button_state: Dict[str, float] = {}
        # Track button index 1 (second physical button) for verdict detection
        self._last_verdict_state: Dict[str, float] = {}
        # Track encoder_obs[1].io_inputs for failure-during-recording detection
        self._last_failure_button_state: Dict[str, float] = {}

        # Track original PD gains
        self.kp_gains: Dict[str, np.ndarray] = {}
        self.kd_gains: Dict[str, np.ndarray] = {}

        # Soft-pause state
        self._pause_until: float = 0.0
        self._pause_timer: Optional[threading.Timer] = None
        # Gate: soft_pause() is a no-op unless recording is active.
        # Call enable_estop() when recording starts, disable_estop() when it ends.
        self._estop_enabled: bool = False

        # Set by _on_pause_expired() after return_to_home() completes so that
        # the recording session loop knows to exit cleanly.
        self._session_estop_event = threading.Event()

        # Optional footpedal — attached in setup_for_teleop_recording()
        self._footpedal: Optional["FootPedal"] = None

        # Optional filter on each tick's leader arm joints, set by controllers whose
        # leaders are read-only (raiden.control.gello's LeaderStreamGuard):
        # filter(side, leader_arm, last_commanded, follower) -> the arm command, or
        # None to hold the arm and stop the session. None (YAM teaching handles)
        # leaves the leader loop as it was.
        self.leader_filter: Optional[Callable] = None

        # Controllers that run their own control loops (raiden.control.vr) register
        # here, so stop_teleoperation() and emergency_stop() reach them.
        self._teleop_drivers: list = []

        # Last 7-DOF position commanded to each follower (arm joints + gripper).
        # Updated by every teleop loop (leader-follower, SpaceMouse, raiden.control's) so the
        # recorder can capture the commanded pose alongside the observed pose.
        self._last_commanded_pos: Dict[str, Optional[np.ndarray]] = {
            "right": None,
            "left": None,
        }

    def check_can_interfaces(self) -> bool:
        """Check if required CAN interfaces are available"""
        required_interfaces = []

        if self.use_right_follower:
            required_interfaces.append("can_follower_r")
        if self.use_left_follower:
            required_interfaces.append("can_follower_l")
        if self.use_right_leader:
            required_interfaces.append("can_leader_r")
        if self.use_left_leader:
            required_interfaces.append("can_leader_l")

        from raiden.hardware import active

        missing_interfaces = active().missing_can_interfaces(required_interfaces)

        if missing_interfaces:
            raise RuntimeError(
                f"Missing or unavailable CAN interfaces: {', '.join(missing_interfaces)}"
            )

        print("✓ All required CAN interfaces are available")
        return True

    def initialize_robots(self, gravity_comp_mode: bool = False) -> None:
        """Initialize robots

        Args:
            gravity_comp_mode: If True, disable position control for free movement
        """
        print("\nInitializing robots...")

        # Each arm is on its own CAN bus, so all four can be initialized in
        # parallel.  Results and exceptions are collected via shared dicts.
        results: Dict[str, object] = {}
        errors: Dict[str, Exception] = {}

        from raiden.hardware import active

        backend = active()

        def _init(name: str, channel: str, gripper_type) -> None:
            print(f"  - Initializing {name}...")
            side, role = name.split()
            try:
                results[name] = backend.make_arm(
                    role=role, side=side, channel=channel, gripper_type=gripper_type
                )
            except Exception as exc:
                errors[name] = exc

        threads = []
        if self.use_right_follower:
            threads.append(
                threading.Thread(
                    target=_init,
                    args=("right follower", "can_follower_r", GripperType.LINEAR_4310),
                    daemon=True,
                )
            )
        if self.use_left_follower:
            threads.append(
                threading.Thread(
                    target=_init,
                    args=("left follower", "can_follower_l", GripperType.LINEAR_4310),
                    daemon=True,
                )
            )
        if self.use_right_leader:
            threads.append(
                threading.Thread(
                    target=_init,
                    args=(
                        "right leader",
                        "can_leader_r",
                        GripperType.YAM_TEACHING_HANDLE,
                    ),
                    daemon=True,
                )
            )
        if self.use_left_leader:
            threads.append(
                threading.Thread(
                    target=_init,
                    args=(
                        "left leader",
                        "can_leader_l",
                        GripperType.YAM_TEACHING_HANDLE,
                    ),
                    daemon=True,
                )
            )

        for t in threads:
            t.start()
        for t in threads:
            t.join()

        if errors:
            # Close the arms that DID come up before propagating. Without this they are abandoned
            # with their CAN buses open: a leak on every failed init, and the reason a caller cannot
            # simply retry (the retry would race the handles this attempt still holds). Runs only on
            # the failure path, so no successful init is affected.
            for _name, _robot in list(results.items()):
                try:
                    _robot.close()
                    print(f"  - closed {_name} after a failed initialization")
                except Exception as _exc:  # noqa: BLE001
                    print(f"  - WARNING: could not close {_name} after failure: {_exc}")
            results.clear()
            raise RuntimeError(f"Robot initialization failed: {errors}")

        if self.use_right_follower:
            self.follower_r = results["right follower"]
            self.follower_r.update_kp_kd(kp=FOLLOWER_KP, kd=FOLLOWER_KD)
            self.kp_gains["follower_r"] = FOLLOWER_KP.copy()
            self.kd_gains["follower_r"] = FOLLOWER_KD.copy()
        if self.use_left_follower:
            self.follower_l = results["left follower"]
            self.follower_l.update_kp_kd(kp=FOLLOWER_KP, kd=FOLLOWER_KD)
            self.kp_gains["follower_l"] = FOLLOWER_KP.copy()
            self.kd_gains["follower_l"] = FOLLOWER_KD.copy()
        # The teaching-handle leader arm is lighter than the follower (no heavy
        # gripper), so the default gravity_comp_factor=1.3 over-compensates.
        _LEADER_GRAVITY_COMP_FACTOR = 1.1

        if self.use_right_leader:
            leader_r_base = results["right leader"]
            leader_r_base.gravity_comp_factor = _LEADER_GRAVITY_COMP_FACTOR
            self.leader_r = YAMLeaderRobot(leader_r_base)
            self.last_button_state["leader_r"] = 0.0
            self._last_verdict_state["leader_r_top"] = 0.0
            self._last_verdict_state["leader_r_bottom"] = 0.0
            self._last_failure_button_state["leader_r"] = 0.0
            self.kp_gains["leader_r"] = self.leader_r._robot._kp.copy()
            self.kd_gains["leader_r"] = self.leader_r._robot._kd.copy()
        if self.use_left_leader:
            leader_l_base = results["left leader"]
            leader_l_base.gravity_comp_factor = _LEADER_GRAVITY_COMP_FACTOR
            self.leader_l = YAMLeaderRobot(leader_l_base)
            self.last_button_state["leader_l"] = 0.0
            self._last_verdict_state["leader_l_top"] = 0.0
            self._last_verdict_state["leader_l_bottom"] = 0.0
            self._last_failure_button_state["leader_l"] = 0.0
            self.kp_gains["leader_l"] = self.leader_l._robot._kp.copy()
            self.kd_gains["leader_l"] = self.leader_l._robot._kd.copy()

        print("✓ All robots initialized")
        print(f"  Follower kp: {FOLLOWER_KP}")
        print(f"  Follower kd: {FOLLOWER_KD}")

        # Enable gravity compensation mode if requested
        if gravity_comp_mode:
            self.enable_gravity_compensation()

    def enable_gravity_compensation(self) -> None:
        """Enable gravity compensation mode (free movement with zero stiffness)"""
        print("  - Enabling gravity compensation mode...")

        if self.leader_r:
            self.leader_r.update_kp_kd(kp=np.zeros(6), kd=np.zeros(6))
        if self.leader_l:
            self.leader_l.update_kp_kd(kp=np.zeros(6), kd=np.zeros(6))
        if self.follower_r:
            self.follower_r.update_kp_kd(kp=np.zeros(7), kd=np.zeros(7))
        if self.follower_l:
            self.follower_l.update_kp_kd(kp=np.zeros(7), kd=np.zeros(7))

        print("✓ Gravity compensation mode enabled (robots free to move by hand)")

    def disable_gravity_compensation(self) -> None:
        """Restore position control (disable gravity compensation mode)"""
        print("  - Restoring position control...")

        if self.leader_r and "leader_r" in self.kp_gains:
            self.leader_r.update_kp_kd(
                kp=self.kp_gains["leader_r"], kd=self.kd_gains["leader_r"]
            )
        if self.leader_l and "leader_l" in self.kp_gains:
            self.leader_l.update_kp_kd(
                kp=self.kp_gains["leader_l"], kd=self.kd_gains["leader_l"]
            )
        if self.follower_r and "follower_r" in self.kp_gains:
            self.follower_r.update_kp_kd(
                kp=self.kp_gains["follower_r"], kd=self.kd_gains["follower_r"]
            )
        if self.follower_l and "follower_l" in self.kp_gains:
            self.follower_l.update_kp_kd(
                kp=self.kp_gains["follower_l"], kd=self.kd_gains["follower_l"]
            )

        print("✓ Position control restored")

    def move_to_home_positions(self, simultaneous: bool = True) -> None:
        """Move all robots to home positions

        Args:
            simultaneous: If True, move all arms simultaneously using threads
        """
        print("\nMoving all arms to home positions...")

        if simultaneous:
            threads = []

            def move_to_home(robot, target_pos, name):
                print(f"  - Moving {name}...")
                smooth_move_joints(robot, target_pos, time_interval_s=2.0, steps=200)
                print(f"  - {name} reached home")

            if self.follower_r:
                threads.append(
                    threading.Thread(
                        target=move_to_home,
                        args=(self.follower_r, FOLLOWER_HOME_POS, "right_follower"),
                    )
                )
            if self.follower_l:
                threads.append(
                    threading.Thread(
                        target=move_to_home,
                        args=(self.follower_l, FOLLOWER_HOME_POS, "left_follower"),
                    )
                )
            if self.leader_r:
                threads.append(
                    threading.Thread(
                        target=move_to_home,
                        args=(self.leader_r._robot, LEADER_HOME_POS, "right_leader"),
                    )
                )
            if self.leader_l:
                threads.append(
                    threading.Thread(
                        target=move_to_home,
                        args=(self.leader_l._robot, LEADER_HOME_POS, "left_leader"),
                    )
                )

            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
        else:
            # Sequential movement
            if self.follower_r:
                print("  - Moving right follower...")
                smooth_move_joints(self.follower_r, FOLLOWER_HOME_POS)
            if self.follower_l:
                print("  - Moving left follower...")
                smooth_move_joints(self.follower_l, FOLLOWER_HOME_POS)
            if self.leader_r:
                print("  - Moving right leader...")
                smooth_move_joints(self.leader_r._robot, LEADER_HOME_POS)
            if self.leader_l:
                print("  - Moving left leader...")
                smooth_move_joints(self.leader_l._robot, LEADER_HOME_POS)

        print("✓ All arms at home positions")

    def get_all_observations(self) -> Dict[str, Dict[str, np.ndarray]]:
        """Get full observations (joint_pos, joint_vel, joint_torque) from all robots.

        Returns:
            Dict mapping robot name to observation dict.
            Leaders return 6-DoF arrays; followers return 7-DoF (arm + gripper).
        """
        obs: Dict[str, Dict[str, np.ndarray]] = {}

        if self.leader_r:
            obs["leader_r"] = self.leader_r._robot.get_observations()
        if self.leader_l:
            obs["leader_l"] = self.leader_l._robot.get_observations()
        if self.follower_r:
            obs["follower_r"] = self.follower_r.get_observations()
        if self.follower_l:
            obs["follower_l"] = self.follower_l.get_observations()

        return obs

    def get_last_commanded_positions(self) -> Dict[str, Optional[np.ndarray]]:
        """Return the last 7-DOF position commanded to each follower arm.

        Returns a dict with keys ``"follower_r"`` and ``"follower_l"``, each
        mapping to a ``(7,)`` float32 array or ``None`` if no command has been
        issued yet (e.g. at the start of an episode before the first teleop step).
        """
        return {
            "follower_r": self._last_commanded_pos["right"].copy()
            if self._last_commanded_pos["right"] is not None
            else None,
            "follower_l": self._last_commanded_pos["left"].copy()
            if self._last_commanded_pos["left"] is not None
            else None,
        }

    def get_joint_positions(self) -> Dict[str, np.ndarray]:
        """Get current joint positions of all robots

        Returns:
            Dictionary mapping robot names to joint positions
        """
        positions = {}

        if self.follower_r:
            positions["follower_r"] = self.follower_r.get_joint_pos()
        if self.follower_l:
            positions["follower_l"] = self.follower_l.get_joint_pos()
        if self.leader_r:
            positions["leader_r"] = self.leader_r.get_joint_pos()
        if self.leader_l:
            positions["leader_l"] = self.leader_l.get_joint_pos()

        return positions

    def check_button_press(self) -> Optional[str]:
        """Check if any leader button was pressed (rising edge detection)

        Returns:
            Name of leader that was pressed ("leader_r" or "leader_l"), or None
        """
        if self.leader_r:
            _, button_state = self.leader_r.get_info()
            current_button = button_state[0]

            # Detect rising edge
            if current_button > 0.5 and self.last_button_state["leader_r"] < 0.5:
                self.last_button_state["leader_r"] = current_button
                return "leader_r"

            self.last_button_state["leader_r"] = current_button

        if self.leader_l:
            _, button_state = self.leader_l.get_info()
            current_button = button_state[0]

            # Detect rising edge
            if current_button > 0.5 and self.last_button_state["leader_l"] < 0.5:
                self.last_button_state["leader_l"] = current_button
                return "leader_l"

            self.last_button_state["leader_l"] = current_button

        return None

    def check_verdict_button(self) -> Optional[str]:
        """Check if a verdict button was pressed on any leader arm.

        The top button    (io_inputs[0]) signals "success".
        The bottom button (io_inputs[1]) signals "failure".
        Uses rising-edge detection per button.

        Returns:
            "success", "failure", or None.
        """
        for name, leader in [("leader_r", self.leader_r), ("leader_l", self.leader_l)]:
            if leader is None:
                continue
            try:
                _, io_inputs = leader.get_info()
                top = float(io_inputs[0]) if len(io_inputs) > 0 else 0.0
                bottom = float(io_inputs[1]) if len(io_inputs) > 1 else 0.0
                prev_top = self._last_verdict_state.get(f"{name}_top", 0.0)
                prev_bottom = self._last_verdict_state.get(f"{name}_bottom", 0.0)

                self._last_verdict_state[f"{name}_top"] = top
                self._last_verdict_state[f"{name}_bottom"] = bottom

                # Rising edge on top button → success
                if top > 0.5 and prev_top < 0.5:
                    return "success"
                # Rising edge on bottom button → failure
                if bottom > 0.5 and prev_bottom < 0.5:
                    return "failure"
            except Exception:
                pass
        return None

    def check_failure_button(self) -> bool:
        """Check if the failure button (encoder_obs[0].io_inputs[1]) was pressed.

        Returns True on the rising edge so the caller can immediately stop
        recording and mark the demonstration as failure.
        """
        for name, leader in [("leader_r", self.leader_r), ("leader_l", self.leader_l)]:
            if leader is None:
                continue
            try:
                io_inputs = leader.get_encoder_io(encoder_idx=0)
                current = float(io_inputs[1]) if len(io_inputs) > 1 else 0.0
                prev = self._last_failure_button_state.get(name, 0.0)
                self._last_failure_button_state[name] = current
                if current > 0.5 and prev < 0.5:
                    return True
            except Exception:
                pass
        return False

    def has_robots(self) -> bool:
        """Check if any robots are initialized

        Returns:
            True if at least one robot is initialized, False otherwise
        """
        return (
            self.follower_r is not None
            or self.follower_l is not None
            or self.leader_r is not None
            or self.leader_l is not None
        )

    def enable_estop(self) -> None:
        """Allow the footpedal to trigger soft_pause().  Call when recording starts."""
        self._estop_enabled = True

    def disable_estop(self) -> None:
        """Prevent footpedal from triggering soft_pause().  Call when recording ends."""
        self._estop_enabled = False
        if self._pause_timer is not None:
            self._pause_timer.cancel()
            self._pause_timer = None

    def soft_pause(self, duration: float = 5.0) -> None:
        """Freeze all arms at their current positions for *duration* seconds,
        then call return_to_home().

        Safe to call from any thread (e.g. the footpedal callback thread).
        Pressing the pedal again while paused cancels the running timer and
        resets the countdown.

        No-op when recording is not active (i.e. _estop_enabled is False).
        """
        if not self._estop_enabled:
            return
        self._pause_until = time.monotonic() + duration
        print(
            f"\n  [FootPedal] Soft pause — holding all arms for {duration:.0f}s, "
            "then returning to home"
        )

        if self._pause_timer is not None:
            self._pause_timer.cancel()
        self._pause_timer = threading.Timer(duration, self._on_pause_expired)
        self._pause_timer.daemon = True
        self._pause_timer.start()

    def _on_pause_expired(self) -> None:
        """Called by the soft-pause timer thread after the hold duration elapses.

        Only signals the main thread to exit — robot operations (return_to_home,
        close) are intentionally left to the main thread to avoid racing on the
        CAN bus with check_button_press().
        """
        self._pause_timer = None
        print("\n  [FootPedal] Hold complete — signalling session stop.")
        self._session_estop_event.set()

    @property
    def session_estop_requested(self) -> bool:
        """True after the footpedal has triggered a soft-pause and the arms
        have returned home.  Signals the recording loop to exit cleanly."""
        return self._session_estop_event.is_set()

    def _teleoperation_control_loop(self, side: str):
        """Run teleoperation control loop for one side"""
        if side == "right":
            leader = self.leader_r
            follower = self.follower_r
            leader_name = "leader_r"
        else:
            leader = self.leader_l
            follower = self.follower_l
            leader_name = "leader_l"

        if not leader or not follower:
            return

        hold_leader_pos: Optional[np.ndarray] = None
        hold_follower_pos: Optional[np.ndarray] = None
        was_paused = False
        follower_gripper_cmd = follower.get_joint_pos()[6]

        while not self._teleop_shutdown.is_set():
            try:
                now_paused = time.monotonic() < self._pause_until

                if now_paused:
                    if not was_paused:
                        # Capture positions of both arms at the start of the pause
                        hold_leader_pos = leader.get_joint_pos()
                        hold_follower_pos = follower.get_joint_pos()
                        # Restore leader PD gains so it can actively hold position
                        if leader_name in self.kp_gains:
                            leader.update_kp_kd(
                                kp=self.kp_gains[leader_name],
                                kd=self.kd_gains[leader_name],
                            )
                        was_paused = True

                    leader.command_joint_pos(hold_leader_pos)
                    follower.command_joint_pos(hold_follower_pos)
                    time.sleep(0.01)
                    continue

                # Hold just expired — if the session is stopping, exit before
                # doing any new CAN reads to avoid racing with shutdown.
                if self._session_estop_event.is_set():
                    break

                # Normal teleoperation
                leader_pos, _ = leader.get_info()
                leader.command_joint_pos(leader_pos[:6])

                # Gripper control: map leader encoder (0–1) directly to follower.
                follower_gripper_cmd = float(np.clip(leader_pos[6], 0.0, 1.0))
                arm_cmd = leader_pos[:6]
                if self.leader_filter is not None:
                    arm_cmd = self.leader_filter(
                        side, arm_cmd, self._last_commanded_pos.get(side), follower
                    )
                    if arm_cmd is None:
                        # Hold the last safe pose (PD keeps it), then stop the
                        # session; return_to_home runs on the main thread.
                        prev = self._last_commanded_pos.get(side)
                        if prev is not None:
                            follower.command_joint_pos(prev)
                        self._session_estop_event.set()
                        break
                follower_cmd = np.append(arm_cmd, follower_gripper_cmd)

                follower.command_joint_pos(follower_cmd)
                self._last_commanded_pos[side] = follower_cmd
                time.sleep(0.01)  # 100 Hz — matches inference command rate

            except Exception as e:
                print(f"  - Error in {side} teleoperation: {e}")
                break

    def start_teleoperation(self):
        """Start teleoperation control loops (followers follow leaders)."""
        # Create shutdown event for teleoperation
        self._teleop_shutdown = threading.Event()
        self._teleop_threads = []

        if self.leader_r and self.follower_r:
            thread = threading.Thread(
                target=self._teleoperation_control_loop,
                args=("right",),
                name="teleop-right",
                daemon=True,
            )
            thread.start()
            self._teleop_threads.append(thread)

        if self.leader_l and self.follower_l:
            thread = threading.Thread(
                target=self._teleoperation_control_loop,
                args=("left",),
                name="teleop-left",
                daemon=True,
            )
            thread.start()
            self._teleop_threads.append(thread)

        if self._teleop_threads:
            time.sleep(0.1)  # Give threads time to start
            print("✓ Teleoperation active (followers will follow leaders)")

    def stop_teleoperation(self):
        """Stop all teleoperation control loops (leader-follower, SpaceMouse, registered drivers)."""
        if hasattr(self, "_teleop_shutdown"):
            self._teleop_shutdown.set()
            if hasattr(self, "_teleop_threads"):
                for thread in self._teleop_threads:
                    thread.join(timeout=1.0)
                self._teleop_threads.clear()
        self.stop_spacemouse_teleop()
        self.stop_pose_teleop()
        for driver in list(self._teleop_drivers):
            driver.stop()

    # -------------------------------------------------------------------------
    # SpaceMouse Cartesian velocity teleop
    # -------------------------------------------------------------------------

    def attach_spacemice(
        self,
        path_r: str = "/dev/hidraw4",
        path_l: str = "/dev/hidraw5",
    ) -> None:
        """Open two SpaceMice for Cartesian velocity teleop.

        Each handle refers to one physical device regardless of how many HID
        interfaces it exposes. Paths are ``/dev/hidrawN`` on Linux or hidapi's
        ``DevSrvsID:<n>`` on macOS; ``python -m raiden.robot.spacemouse`` lists
        the connected devices.

        Args:
            path_r: hidraw path for the right-arm SpaceMouse (e.g. /dev/hidraw4).
            path_l: hidraw path for the left-arm SpaceMouse (e.g. /dev/hidraw5).
        """
        from .spacemouse import open_spacemouse

        print("Opening SpaceMice...")
        if self.follower_r is not None:
            self._spacemouse_r = open_spacemouse(path_r)
            print(f"  ✓ SpaceMouse R ({path_r})")
        if self.follower_l is not None:
            self._spacemouse_l = open_spacemouse(path_l)
            print(f"  ✓ SpaceMouse L ({path_l})")

    def warmup_spacemouse_ik(
        self, dt: float = 0.01, compiled: Optional[dict] = None
    ) -> None:
        """Pre-warm the pyroki/J-PARSE JIT for both SpaceMouse arms.

        Uses ``compiled`` (:func:`compile_teleop_ik`'s result) when it covers every follower,
        else compiles now. Compile before the arms start where possible
        (``SpaceMouseInterface.open()`` does): compiling holds the GIL for seconds, long
        enough for the motors' CAN watchdog to fire. Call this *before* showing the READY
        prompt so that no JIT compilation happens after the user starts recording.

        Stores results in ``self._prewarmed_ik`` keyed by side ("right"/"left").
        """
        sides = [
            side
            for side, follower in (
                ("right", self.follower_r),
                ("left", self.follower_l),
            )
            if follower is not None
        ]
        if compiled is not None and all(side in compiled for side in sides):
            self._prewarmed_ik = {side: compiled[side] for side in sides}
            return
        self._prewarmed_ik = compile_teleop_ik(sides, dt)

    def start_spacemouse_teleop(
        self,
        vel_scale: float = 0.05,
        rot_scale: float = 0.5,
        dt: float = 0.01,
        invert_rotation: bool = False,
    ) -> None:
        """Start SpaceMouse Cartesian velocity teleop threads.

        SpaceMouse axis values (−1 to 1) are treated as velocities: each step
        the EE pose is advanced by ``axis_value * scale * dt`` in the current
        EE frame, then differential IK maps the new target pose to joint angles.

        Args:
            vel_scale:        Max translational speed in m/s at full deflection.
            rot_scale:        Max rotational speed in rad/s at full deflection.
            dt:               Control loop period in seconds (default 50 Hz).
            invert_rotation:  If True, negate all rotation axes.
        """
        if not hasattr(self, "_spacemouse_r") and not hasattr(self, "_spacemouse_l"):
            raise RuntimeError(
                "Call attach_spacemice() before start_spacemouse_teleop()."
            )

        self._spacemouse_shutdown = threading.Event()
        self._spacemouse_threads: list = []
        # Latest state from each device — updated by blocking reader threads.
        self._spacemouse_states: dict = {"right": None, "left": None}
        self._spacemouse_state_lock = threading.Lock()

        for side, device in [
            ("right", getattr(self, "_spacemouse_r", None)),
            ("left", getattr(self, "_spacemouse_l", None)),
        ]:
            if device is None:
                continue

            # Dedicated reader thread so read() can block without stalling control.
            def _reader(s=side, d=device) -> None:
                while not self._spacemouse_shutdown.is_set():
                    state = d.read()
                    with self._spacemouse_state_lock:
                        self._spacemouse_states[s] = state

            t = threading.Thread(
                target=_reader, name=f"spacemouse-reader-{side}", daemon=True
            )
            t.start()
            self._spacemouse_threads.append(t)

        for side, device, follower in [
            ("right", getattr(self, "_spacemouse_r", None), self.follower_r),
            ("left", getattr(self, "_spacemouse_l", None), self.follower_l),
        ]:
            if follower is None or device is None:
                continue
            t = threading.Thread(
                target=self._spacemouse_control_loop,
                args=(side, device, vel_scale, rot_scale, dt, invert_rotation),
                name=f"spacemouse-{side}",
                daemon=True,
            )
            t.start()
            self._spacemouse_threads.append(t)

        print("✓ SpaceMouse teleop active")

    # -------------------------------------------------------------------------
    # Pose-target teleop (``--control viser``: gizmos set the targets)
    # -------------------------------------------------------------------------

    def flange_pose(self, side: str, joints: np.ndarray) -> np.ndarray:
        """Pose of link_6 in the arm's base frame (the frame the J-PARSE IK works
        in) for six follower-order joint angles. Needs warmup_spacemouse_ik()."""
        pk_robot, link6_idx, _ = self._prewarmed_ik[side]
        poses = pk_robot.forward_kinematics(jnp.asarray(np.asarray(joints[:6])[::-1]))
        return np.array(jaxlie.SE3(poses[link6_idx]).as_matrix()) @ _T_LINK6_TO_TCP

    def start_pose_teleop(
        self,
        source,
        dt: float = 0.01,
        max_step_m: float = 0.07,
        max_step_rad: float = 0.8,
    ) -> None:
        """Track a target pose per arm, as SpaceMouse teleop tracks its integrated target.

        ``source`` supplies, per side: ``goal(side)`` -> 4x4 link_6 target in the
        arm's base frame (None: hold), ``gripper(side)`` -> commanded gripper
        (0 closed, 1 open; None: keep), and receives ``reached(side, pose)``
        with the pose the IK reached each step. A goal farther than
        ``max_step_m`` / ``max_step_rad`` is approached at the SpaceMouse's
        full-deflection rate, so a gizmo dragged across the table does not
        jerk the arm.
        """
        self._pose_shutdown = threading.Event()
        self._pose_resync = {s: threading.Event() for s in ("right", "left")}
        self._pose_threads = []
        for side, follower in (("right", self.follower_r), ("left", self.follower_l)):
            if follower is None:
                continue
            t = threading.Thread(
                target=self._pose_control_loop,
                args=(side, source, dt, max_step_m, max_step_rad),
                name=f"pose-teleop-{side}",
                daemon=True,
            )
            t.start()
            self._pose_threads.append(t)
        print("✓ Pose-target teleop active")

    def resync_pose_teleop(self, side: str) -> None:
        """Restart ``side``'s pose-teleop IK from its measured joints on the next tick."""
        event = getattr(self, "_pose_resync", {}).get(side)
        if event is not None:
            event.set()

    def stop_pose_teleop(self) -> None:
        if hasattr(self, "_pose_shutdown"):
            self._pose_shutdown.set()
            for t in getattr(self, "_pose_threads", []):
                t.join(timeout=1.0)
            self._pose_threads = []

    def _pose_control_loop(
        self, side: str, source, dt: float, max_step_m: float, max_step_rad: float
    ) -> None:
        """J-PARSE IK toward ``source.goal(side)``; pause and e-stop as the SpaceMouse loop."""
        follower = self.follower_r if side == "right" else self.follower_l
        prewarmed = getattr(self, "_prewarmed_ik", {}).get(side)
        if prewarmed is None:
            self._prewarmed_ik = {
                **getattr(self, "_prewarmed_ik", {}),
                side: _setup_pyroki(dt),
            }
            prewarmed = self._prewarmed_ik[side]
        pk_robot, link6_idx, step_jit = prewarmed
        home_cfg = np.zeros(6, dtype=np.float64)

        def fk(q: np.ndarray) -> np.ndarray:
            poses = pk_robot.forward_kinematics(jnp.asarray(q))
            return np.array(jaxlie.SE3(poses[link6_idx]).as_matrix()) @ _T_LINK6_TO_TCP

        def ik_step(q: np.ndarray, T_target: np.ndarray) -> np.ndarray:
            T_link6 = T_target @ _T_TCP_TO_LINK6
            xyzw = Rotation.from_matrix(T_link6[:3, :3]).as_quat()
            q_new, _ = step_jit(
                robot=pk_robot,
                cfg=q.astype(np.float64),
                target_link_index=link6_idx,
                target_position=T_link6[:3, 3],
                target_wxyz=np.array([xyzw[3], xyzw[0], xyzw[1], xyzw[2]]),
                method="jparse",
                dt=dt,
                home_cfg=home_cfg,
            )
            return np.asarray(q_new)

        def bounded(T_goal: np.ndarray, T_now: np.ndarray) -> np.ndarray:
            """T_goal, or the pose max_step_m / max_step_rad from T_now toward it."""
            out = T_goal.copy()
            step = T_goal[:3, 3] - T_now[:3, 3]
            n = float(np.linalg.norm(step))
            if n > max_step_m:
                out[:3, 3] = T_now[:3, 3] + step * (max_step_m / n)
            turn = Rotation.from_matrix(T_goal[:3, :3] @ T_now[:3, :3].T).as_rotvec()
            a = float(np.linalg.norm(turn))
            if a > max_step_rad:
                out[:3, :3] = (
                    Rotation.from_rotvec(turn * (max_step_rad / a)).as_matrix()
                    @ T_now[:3, :3]
                )
            return out

        # As in the SpaceMouse loop: the IK state is virtual (seeded from the
        # arm once, then integrated), and pyroki's joint order is reversed.
        q_full = follower.get_joint_pos()
        q_arm = q_full[:6][::-1].copy()
        gripper = float(q_full[6])
        hold_pos: Optional[np.ndarray] = None
        was_paused = False
        while not self._pose_shutdown.is_set():
            try:
                loop_start = time.monotonic()
                if time.monotonic() < self._pause_until:
                    if not was_paused:
                        hold_pos = follower.get_joint_pos().copy()
                        hold_pos[6] = gripper
                        was_paused = True
                    follower.command_joint_pos(hold_pos)
                    time.sleep(dt)
                    continue
                if self._session_estop_event.is_set():
                    break
                if was_paused:
                    q_arm = follower.get_joint_pos()[:6][::-1].copy()
                    was_paused = False
                resync = getattr(self, "_pose_resync", {}).get(side)
                if resync is not None and resync.is_set():
                    resync.clear()
                    q_arm = follower.get_joint_pos()[:6][::-1].copy()
                T_now = fk(q_arm)
                T_goal = source.goal(side)
                if T_goal is not None:
                    q_arm = ik_step(
                        q_arm, bounded(np.asarray(T_goal, dtype=float), T_now)
                    )
                value = source.gripper(side)
                if value is not None:
                    gripper = float(np.clip(value, 0.0, 1.0))
                cmd = np.append(q_arm[::-1], gripper)
                follower.command_joint_pos(cmd)
                self._last_commanded_pos[side] = cmd.copy()
                source.reached(side, fk(q_arm))
                remaining = dt - (time.monotonic() - loop_start)
                if remaining > 0:
                    time.sleep(remaining)
            except Exception as e:
                print(f"  Pose teleop {side} loop error: {e}")
                time.sleep(dt)

    def stop_spacemouse_teleop(self) -> None:
        """Stop SpaceMouse teleop threads."""
        if hasattr(self, "_spacemouse_shutdown"):
            self._spacemouse_shutdown.set()
            if hasattr(self, "_spacemouse_threads"):
                for t in self._spacemouse_threads:
                    t.join(timeout=1.0)
                self._spacemouse_threads.clear()

    def _spacemouse_control_loop(
        self,
        side: str,
        device,
        vel_scale: float,
        rot_scale: float,
        dt: float,
        invert_rotation: bool = False,
    ) -> None:
        """Velocity integration + J-PARSE IK + command loop for one arm.

        Delegates axis mapping and target pose computation to
        ``spacemouse_to_target_pose()`` (world-frame translation, EE-frame rotation).

        Uses pyroki + J-PARSE for singularity-aware velocity IK. The JIT-compiled
        step function is warmed up here before the loop starts so the first command
        is not delayed by JAX tracing.

        Gripper: Button 0 → close (0.0), Button 1 → open (1.0).
        """
        follower = self.follower_r if side == "right" else self.follower_l

        prewarmed = getattr(self, "_prewarmed_ik", {}).get(side)
        if prewarmed is not None:
            pk_robot, link6_idx, step_jit = prewarmed
        else:
            print(
                f"  [SpaceMouse {side}] Setting up J-PARSE IK (JIT warmup)...",
                flush=True,
            )
            pk_robot, link6_idx, step_jit = _setup_pyroki(dt)
            print(f"  [SpaceMouse {side}] IK ready.", flush=True)

        _home_cfg = np.zeros(6, dtype=np.float64)

        def _fk_tcp(q: np.ndarray) -> np.ndarray:
            """FK of the grasp_site: link_6 pose × fixed offset → 4×4 matrix."""
            poses = pk_robot.forward_kinematics(jnp.asarray(q))
            T_link6 = np.array(jaxlie.SE3(poses[link6_idx]).as_matrix())
            return T_link6 @ _T_LINK6_TO_TCP

        def _ik_step(q: np.ndarray, T_target_tcp: np.ndarray) -> np.ndarray:
            """One J-PARSE step: grasp_site target → new joint config."""
            # Convert grasp_site target to link_6 target frame.
            T_target_link6 = T_target_tcp @ _T_TCP_TO_LINK6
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
            return np.asarray(q_new)

        hold_pos: Optional[np.ndarray] = None
        was_paused = False

        # Seed the virtual arm state from the real robot once at startup.
        # After this, q_arm is updated from the IK result each step (not re-read
        # from the robot), matching the sim loop and avoiding servo-lag artifacts
        # that would corrupt the rotation matrix used as the rotation frame.
        #
        # Pyroki/URDF joint order is reversed vs i2rt/MuJoCo order, so reverse
        # at the two boundaries: reading from robot and commanding the robot.
        q_full_init = follower.get_joint_pos()
        q_arm = q_full_init[:6][::-1].copy()  # MuJoCo→pyroki
        gripper = q_full_init[6]

        while not self._spacemouse_shutdown.is_set():
            try:
                loop_start = time.monotonic()

                # --- soft pause (footpedal e-stop) ---
                now_paused = time.monotonic() < self._pause_until
                if now_paused:
                    if not was_paused:
                        hold_pos = follower.get_joint_pos().copy()
                        # Keep the commanded (virtual) gripper value: the
                        # measured position sits at the grasped object's
                        # surface, and commanding it would zero the position
                        # error and release the grip during the pause.
                        hold_pos[6] = gripper
                        was_paused = True
                    follower.command_joint_pos(hold_pos)
                    time.sleep(dt)
                    continue

                if self._session_estop_event.is_set():
                    break

                if was_paused:
                    # Re-sync the virtual arm state to the actual robot position
                    # after a pause. The gripper is NOT re-synced: the pause held
                    # the commanded value, and re-basing on the measured position
                    # would release any object held against the fingers.
                    q_full_resync = follower.get_joint_pos()
                    q_arm = q_full_resync[:6][::-1].copy()  # MuJoCo→pyroki
                was_paused = False

                # --- read SpaceMouse ---
                # read() blocks until the device sends data; calling it in the
                # control thread would stall the loop when the puck is idle.
                # _spacemouse_states is updated by a dedicated reader thread
                # (started in start_spacemouse_teleop) so we just snapshot it.
                with self._spacemouse_state_lock:
                    state = self._spacemouse_states.get(side)
                if state is None:
                    time.sleep(dt)
                    continue

                T_current = _fk_tcp(q_arm)
                T_target = spacemouse_to_target_pose(
                    state, T_current, vel_scale, rot_scale, invert_rotation
                )

                # --- J-PARSE velocity IK ---
                q_arm = _ik_step(q_arm, T_target)

                # --- gripper buttons ---
                # The gripper command is virtual state integrated from button
                # input, like q_arm: it is NOT re-based on the measured gripper
                # position. Holding the last commanded value after button
                # release maintains a position error against a grasped object,
                # which is what sustains grip force (same as leader-follower,
                # where the leader encoder provides the absolute command).
                # Motor protection when commanding past the block point is
                # handled by i2rt's GripperForceLimiter.
                buttons = getattr(state, "buttons", [])
                if len(buttons) > 0 and buttons[0]:
                    gripper = max(0.0, gripper - _GRIPPER_SPEED * dt)  # close
                elif len(buttons) > 1 and buttons[1]:
                    gripper = min(1.0, gripper + _GRIPPER_SPEED * dt)  # open

                cmd = np.append(q_arm[::-1], gripper)  # pyroki→MuJoCo
                follower.command_joint_pos(cmd)
                self._last_commanded_pos[side] = cmd.copy()

                # --- pace to dt ---
                elapsed = time.monotonic() - loop_start
                remaining = dt - elapsed
                if remaining > 0:
                    time.sleep(remaining)

            except Exception as e:
                print(f"  SpaceMouse {side} loop error: {e}")
                time.sleep(dt)

    def register_teleop_driver(self, driver) -> None:
        """Register a controller's own teleop loop (``stop()``,
        ``on_emergency_stop()``) so ``stop_teleoperation()`` and
        ``emergency_stop()`` reach it."""
        if driver not in self._teleop_drivers:
            self._teleop_drivers.append(driver)

    def signal_ready_with_grippers(self) -> None:
        """Close then re-open both follower grippers once to signal system ready."""
        print("  - Signalling ready: closing and opening grippers...")

        closed_pos = FOLLOWER_HOME_POS.copy()
        closed_pos[6] = 0.0  # closed

        def cycle(robot: Robot) -> None:
            for _ in range(2):
                smooth_move_joints(robot, closed_pos, time_interval_s=0.1, steps=10)
                smooth_move_joints(
                    robot, FOLLOWER_HOME_POS, time_interval_s=0.1, steps=10
                )

        threads = []
        if self.follower_r:
            threads.append(
                threading.Thread(target=cycle, args=(self.follower_r,), daemon=True)
            )
        if self.follower_l:
            threads.append(
                threading.Thread(target=cycle, args=(self.follower_l,), daemon=True)
            )

        for t in threads:
            t.start()
        for t in threads:
            t.join()

    def attach_footpedal(
        self,
        device_path: Optional[str] = None,
        direct_estop: bool = False,
        callback: Optional[callable] = None,
    ) -> None:
        """Attach a footpedal for soft e-stop.  Optional — warns and continues if absent.

        Only the LEFT pedal triggers the e-stop action.  The middle and right
        pedals are reserved for success/failure verdict marking in recorder.py
        and must not trigger a robot e-stop.

        Args:
            device_path: explicit /dev/input/eventN.  Auto-detected if None.
            direct_estop: if True, pressing the left pedal calls
                ``emergency_stop()`` immediately (skips the 5-second
                ``soft_pause`` timer).  Use this in contexts that have no
                teleoperation loop (e.g. the policy server).
            callback: if provided, called (with no arguments) when the left
                pedal is pressed, overriding both ``direct_estop`` and
                ``soft_pause`` behaviour.  Use this to inject pre-estop
                bookkeeping (e.g. setting a server-level flag) before the
                robot stop sequence runs.
        """
        from raiden.robot.footpedal import PEDAL_LEFT

        self._footpedal = try_open_footpedal(device_path)
        if self._footpedal is not None:
            if callback is not None:
                self._footpedal.on_press(
                    lambda code: callback() if code == PEDAL_LEFT else None
                )
            elif direct_estop:
                self._footpedal.on_press(
                    lambda code: self.emergency_stop() if code == PEDAL_LEFT else None
                )
            else:
                self._footpedal.on_press(
                    lambda code: (
                        self.soft_pause(duration=5.0) if code == PEDAL_LEFT else None
                    )
                )
            self._footpedal.start()

    def setup_for_teleop_recording(self):
        """Complete setup for teleoperation-based recording: init -> home -> grav comp"""
        # Check CAN interfaces
        print("Checking CAN interfaces...")
        self.check_can_interfaces()

        # Initialize robots
        self.initialize_robots(gravity_comp_mode=False)

        # Move to home positions
        self.move_to_home_positions(simultaneous=True)

        # Enable gravity compensation mode for leaders only
        print(
            "  - Disabling position control on leaders for gravity compensation mode..."
        )
        if self.leader_r:
            self.leader_r.update_kp_kd(kp=np.zeros(6), kd=np.zeros(6))
        if self.leader_l:
            self.leader_l.update_kp_kd(kp=np.zeros(6), kd=np.zeros(6))
        print("✓ Leaders in gravity compensation mode")

        # Gripper ready signal
        self.signal_ready_with_grippers()

        # Footpedal soft e-stop (optional)
        print("Initializing footpedal...")
        self.attach_footpedal()

    def close(self) -> None:
        """Close all robot instances, stopping their server threads and CAN connections."""
        if self._pause_timer is not None:
            self._pause_timer.cancel()
            self._pause_timer = None
        if self._footpedal is not None:
            self._footpedal.close()
            self._footpedal = None
        if self.follower_r:
            self.follower_r.close()
        if self.follower_l:
            self.follower_l.close()
        if self.leader_r:
            self.leader_r._robot.close()
        if self.leader_l:
            self.leader_l._robot.close()

    def return_to_home(self) -> None:
        """Stop teleop, move to home, re-enable leader gravity comp.

        Does NOT close robot connections — safe to call between recording
        episodes when the session should continue.
        """
        self._estop_enabled = False
        self._session_estop_event.clear()
        print("\nStopping teleoperation...")
        self.stop_teleoperation()

        print("\nMoving arms back to home positions...")
        self.disable_gravity_compensation()
        self.move_to_home_positions(simultaneous=True)
        print("✓ All arms returned to home")

        # Re-enable gravity compensation on leaders so they are ready for the
        # next episode without calling setup_for_teleop_recording() again.
        if self.leader_r:
            self.leader_r.update_kp_kd(kp=np.zeros(6), kd=np.zeros(6))
        if self.leader_l:
            self.leader_l.update_kp_kd(kp=np.zeros(6), kd=np.zeros(6))

    def return_to_home_and_disconnect(self, threshold_rad: float = 0.03) -> None:
        """Move arms toward home, close CAN once all joints are within *threshold_rad*.

        Used by the HG-DAgger looped collector between episodes: it homes every
        arm and closes ALL four CAN buses BEFORE the heavy recording finalize
        (SVO2 flush + np.savez).  Closing CAN first means there are no motor
        threads left for the GIL-hogging save to starve past the DM watchdog —
        the same reason ``DemonstrationRecorder`` shuts robots down before
        writing.

        CAN errors tend to occur in the final timesteps of reaching the exact
        home position, so by monitoring the *actual* joint positions and closing
        the bus as soon as they are close enough, those final-timestep errors are
        avoided.  After this call all CAN connections are closed.  Rebuild with
        ``initialize_robots()`` for the next episode.
        """
        print("\nStopping teleoperation...")
        self.stop_teleoperation()

        print("Moving arms toward home...")
        # Restore PD gains first: leaders may be in zero_torque_mode (passive
        # for takeover) and would sag if commanded home with zero gains.
        self.disable_gravity_compensation()

        # Start home movement on all arms, with a shared stop signal.
        stop_event = threading.Event()
        time.sleep(1.0)

        threads = []
        if self.follower_r and self.follower_r.motor_chain.running:
            threads.append(
                threading.Thread(
                    target=smooth_move_joints,
                    args=(self.follower_r, FOLLOWER_HOME_POS),
                    kwargs={
                        "time_interval_s": 2.5,
                        "steps": 125,
                        "stop_event": stop_event,
                    },
                )
            )
        if self.follower_l and self.follower_l.motor_chain.running:
            threads.append(
                threading.Thread(
                    target=smooth_move_joints,
                    args=(self.follower_l, FOLLOWER_HOME_POS),
                    kwargs={
                        "time_interval_s": 2.5,
                        "steps": 125,
                        "stop_event": stop_event,
                    },
                )
            )
        if self.leader_r and self.leader_r._robot.motor_chain.running:
            threads.append(
                threading.Thread(
                    target=smooth_move_joints,
                    args=(self.leader_r._robot, LEADER_HOME_POS),
                    kwargs={
                        "time_interval_s": 2.5,
                        "steps": 125,
                        "stop_event": stop_event,
                    },
                )
            )
        if self.leader_l and self.leader_l._robot.motor_chain.running:
            threads.append(
                threading.Thread(
                    target=smooth_move_joints,
                    args=(self.leader_l._robot, LEADER_HOME_POS),
                    kwargs={
                        "time_interval_s": 2.5,
                        "steps": 125,
                        "stop_event": stop_event,
                    },
                )
            )

        for t in threads:
            t.start()

        # Monitor actual joint positions — signal stop once close enough.
        while any(t.is_alive() for t in threads):
            if self._all_joints_near_home(threshold_rad):
                stop_event.set()
                break
            time.sleep(0.05)

        for t in threads:
            t.join(timeout=2.0)

        # Shut down CAN — motors hold last position via internal state.
        self.close()
        print("✓ Arms near home — CAN disconnected, safe to unplug.")

    def _all_joints_near_home(self, threshold_rad: float) -> bool:
        """Return True if every active robot's joints are within *threshold_rad* of home.

        Arms with dead CAN are skipped (already in hardware damping mode).
        """
        try:
            if self.follower_r and self.follower_r.motor_chain.running:
                pos = self.follower_r.get_joint_pos()
                if not np.allclose(pos, FOLLOWER_HOME_POS, atol=threshold_rad):
                    return False
            if self.follower_l and self.follower_l.motor_chain.running:
                pos = self.follower_l.get_joint_pos()
                if not np.allclose(pos, FOLLOWER_HOME_POS, atol=threshold_rad):
                    return False
            if self.leader_r and self.leader_r._robot.motor_chain.running:
                pos = self.leader_r.get_joint_pos()
                if not np.allclose(pos, LEADER_HOME_POS, atol=threshold_rad):
                    return False
            if self.leader_l and self.leader_l._robot.motor_chain.running:
                pos = self.leader_l.get_joint_pos()
                if not np.allclose(pos, LEADER_HOME_POS, atol=threshold_rad):
                    return False
        except Exception:
            return False  # CAN already dead — treat as "close enough"
        return True

    def shutdown(self):
        """Complete shutdown: stop teleop -> restore control -> go home -> close robots"""
        time.sleep(1.0)
        self.return_to_home()
        self.close()
        time.sleep(1.0)

    def emergency_stop(self):
        """Emergency stop: hold current positions for 5s, then move all to home"""
        print("\n" + "!" * 60)
        print("  EMERGENCY STOP ACTIVATED")
        print("!" * 60)

        # Step 1: Stop teleoperation threads
        print("\n  Step 1: Stopping teleoperation threads...")
        self.stop_teleoperation()
        print("  Teleoperation stopped.")

        # Step 2: Record current positions of all robots
        print("\n  Step 2: Recording current positions of all arms...")
        hold_positions = self.get_joint_positions()
        for name, pos in hold_positions.items():
            print(f"  - Recorded {name} position: {pos[:3]}...")

        # Step 3: Hold positions for 5 seconds by continuously commanding them
        print("\n  Step 3: Holding all arms at current positions for 5 seconds...")
        start_time = time.time()
        countdown_printed = 5

        while time.time() - start_time < 5.0:
            # Continuously command all robots to hold their positions
            if self.follower_r and "follower_r" in hold_positions:
                self.follower_r.command_joint_pos(hold_positions["follower_r"])
            if self.follower_l and "follower_l" in hold_positions:
                self.follower_l.command_joint_pos(hold_positions["follower_l"])
            if self.leader_r and "leader_r" in hold_positions:
                self.leader_r._robot.command_joint_pos(hold_positions["leader_r"])
            if self.leader_l and "leader_l" in hold_positions:
                self.leader_l._robot.command_joint_pos(hold_positions["leader_l"])

            # Print countdown
            remaining = 5 - int(time.time() - start_time)
            if remaining < countdown_printed and remaining > 0:
                print(f"  - {remaining}...")
                countdown_printed = remaining

            time.sleep(0.01)  # 100 Hz command rate

        # Step 4: Move all arms to home simultaneously
        print("\n  Step 4: Moving all arms to home positions simultaneously...")
        self.disable_gravity_compensation()
        self.move_to_home_positions(simultaneous=True)

        # Detach footpedal before close() so that if emergency_stop() was
        # invoked from the footpedal callback thread, close() does not try to
        # join that same thread (which raises "cannot join current thread").
        self._footpedal = None
        self.close()

        # Controllers with their own loops (raiden.control.*) release their devices:
        # this ends the process before their interface can. Last, so a slow device
        # cannot hold up the arms.
        for driver in list(self._teleop_drivers):
            try:
                driver.on_emergency_stop()
            except Exception as e:
                print(f"  Warning: {type(driver).__name__} did not stop cleanly: {e}")

        print("\n  All arms reached home position.")
        print("  System will now shut down.")
        print("!" * 60 + "\n")
        os._exit(0)

    def cleanup(self) -> None:
        """Cleanup resources and stop robot control threads"""
        self.stop_teleoperation()
        self.close()
        os._exit(0)
