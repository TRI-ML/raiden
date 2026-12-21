"""Passive Dynamixel GELLO leader: config, leader adapter, and teleop interface.

A passive GELLO is a Dynamixel servo arm backdriven by the operator (torque off);
we only *read* it and stream its joint positions to a YAM follower. This is a
distinct path from the YAM teaching-handle CAN leader ([raiden/control/yam.py]).

Three pieces live here:

- **Config** — per-device JSON keyed by nickname under ``GELLO_CONFIG_DIR``, plus a
  role→nickname map (``GELLO_TELEOP_CONFIG``). See :func:`load_gello_for_role`.
- **GelloLeaderRobot** — adapts the read-only GELLO arm to the same surface the
  teleop loop expects from ``YAMLeaderRobot`` (``get_info`` / ``get_joint_pos``),
  with ``command_joint_pos`` / ``update_kp_kd`` as no-ops so the existing
  hold/teleop machinery is safe to call against a device that can't be driven.
- **GelloInterface** — a :class:`TeleopInterface` (``control="gello"``). It opens
  the device(s), assigns them as controller leaders, runs a safe engage handshake
  (match-or-refuse), and reuses the footpedal verdict polling from the YAM/SpaceMouse
  interfaces.

Safety: the per-step slew-clamp + hard-abort guard is :class:`LeaderStreamGuard`, which
the controller's leader loop applies through ``RobotController.leader_filter``; the *engage* gate (refuse to start if the
GELLO is far from the follower's home pose) lives here in :meth:`GelloInterface.start`.
"""

import json
import threading
import time
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np

from raiden._config import GELLO_CONFIG_DIR, GELLO_TELEOP_CONFIG
from raiden.control.base import TeleopInterface
from raiden.robot.footpedal import (
    PEDAL_LEFT,
    PEDAL_MIDDLE,
    PEDAL_RIGHT,
    try_open_footpedal,
)

# Refuse to engage teleop if any GELLO arm joint is more than this far (rad) from
# the follower's current (home) pose — prevents a lurch when streaming begins.
# Tune on hardware. The per-tick stream guards live in the controller as
# _GELLO_SLEW_MAX (follower slew) and _GELLO_LEADER_JUMP_MAX (leader-jump abort).
_GELLO_ENGAGE_MAX_DELTA = 0.5

# Default per-arm calibration used when a config omits fields (from the
# gello-yam-teleop reference configs/gello.yaml).
_DEFAULT_JOINT_IDS = [1, 2, 3, 4, 5, 6]
_DEFAULT_JOINT_SIGNS = [1.0, -1.0, -1.0, -1.0, 1.0, 1.0]
_DEFAULT_GRIPPER_CONFIG = [7, 66, 109]
_DEFAULT_BAUDRATE = 57600


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


# Safe-stream guards for the read-only GELLO leader, whose joint stream may glitch
# or be yanked. Tune on hardware.
#   _GELLO_SLEW_MAX:        max per-tick change applied to the follower (rad). At
#                           the 100 Hz loop this caps follower speed at ~5 rad/s and
#                           smoothly closes any leader-follower gap (engage easing)
#                           over several ticks.
#   _GELLO_LEADER_JUMP_MAX: max believable change in the LEADER's own pose between
#                           consecutive ticks (rad). A larger jump is a bad serial
#                           read or a violent yank → session e-stop (hold then return
#                           home). ~0.3 rad/tick ≈ 30 rad/s, far above human motion,
#                           so it only trips on genuine glitches — and it is invariant
#                           to how far the follower currently lags the leader.
_GELLO_SLEW_MAX = 0.05
_GELLO_LEADER_JUMP_MAX = 0.3


class LeaderStreamGuard:
    """``RobotController.leader_filter`` for a read-only leader (passive GELLO).

    Two independent guards on each tick's leader arm joints:

    1. Abort on a large LEADER self-step: the leader moved impossibly far between
       consecutive ~10 ms ticks. Invariant to how far the follower lags, so the
       engage handoff gap never trips it. Returns None: the loop holds the arm and
       stops the session.
    2. Slew-limit the follower toward the leader, so even a valid large gap is
       closed smoothly over several ticks rather than in one jump.
    """

    def __init__(
        self,
        slew_max: float = _GELLO_SLEW_MAX,
        jump_max: float = _GELLO_LEADER_JUMP_MAX,
    ):
        self._slew_max = slew_max
        self._jump_max = jump_max
        self._prev_leader: dict = {}

    def __call__(self, side, leader_arm, last_cmd, follower):
        prev_leader = self._prev_leader.get(side)
        if prev_leader is not None:
            leader_step = np.abs(leader_arm - prev_leader)
            max_step = float(leader_step.max())
            if max_step > self._jump_max:
                j = int(leader_step.argmax())
                print(
                    f"\n[SAFETY] Dangerously large leader jump on {side} arm — "
                    f"joint {j}: {max_step:.4f} rad in one tick "
                    f"(limit={self._jump_max:.4f} rad). Holding and returning to home."
                )
                return None
        self._prev_leader[side] = leader_arm
        prev_arm = (
            last_cmd[:6] if last_cmd is not None else follower.get_joint_pos()[:6]
        )
        return prev_arm + np.clip(
            leader_arm - prev_arm, -self._slew_max, self._slew_max
        )


class GelloDeviceConfig:
    """One physical GELLO's calibration, loaded from ``<nickname>.json``."""

    def __init__(self, data: dict):
        self.nickname: str = data["nickname"]
        self.port: str = data["port"]
        self.baudrate: int = int(data.get("baudrate", _DEFAULT_BAUDRATE))
        self.joint_ids: List[int] = list(data.get("joint_ids", _DEFAULT_JOINT_IDS))
        self.joint_offsets: List[float] = list(data["joint_offsets"])
        self.joint_signs: List[float] = list(
            data.get("joint_signs", _DEFAULT_JOINT_SIGNS)
        )
        gc = data.get("gripper_config", _DEFAULT_GRIPPER_CONFIG)
        self.gripper_config: Tuple[int, float, float] = (
            int(gc[0]),
            float(gc[1]),
            float(gc[2]),
        )
        # The GELLO driver normalizes the trigger to 0=released, 1=squeezed. The YAM
        # follower uses the opposite convention (1=open, 0=closed), so by default we
        # invert: squeeze ⇒ follower closes. Set false if the gripper is backwards.
        self.gripper_invert: bool = bool(data.get("gripper_invert", True))

    def to_dict(self) -> dict:
        return {
            "nickname": self.nickname,
            "port": self.port,
            "baudrate": self.baudrate,
            "joint_ids": self.joint_ids,
            "joint_offsets": self.joint_offsets,
            "joint_signs": self.joint_signs,
            "gripper_config": list(self.gripper_config),
            "gripper_invert": self.gripper_invert,
        }


def device_config_path(nickname: str) -> Path:
    return GELLO_CONFIG_DIR / f"{nickname}.json"


def load_device_config(nickname: str) -> GelloDeviceConfig:
    path = device_config_path(nickname)
    if not path.exists():
        raise FileNotFoundError(
            f"GELLO device config not found: {path}. "
            f"Run `rd calibrate_gello --nickname {nickname}` to create it."
        )
    with open(path) as f:
        return GelloDeviceConfig(json.load(f))


def save_device_config(cfg: GelloDeviceConfig) -> Path:
    GELLO_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    path = device_config_path(cfg.nickname)
    with open(path, "w") as f:
        json.dump(cfg.to_dict(), f, indent=2)
    return path


def load_role_map() -> dict:
    """Return the role→nickname map (e.g. {"left": "pikachu"}), or {} if unset."""
    path = Path(GELLO_TELEOP_CONFIG)
    if not path.exists():
        return {}
    with open(path) as f:
        return json.load(f)


def set_role(role: str, nickname: str) -> None:
    """Map a role ('left'/'right') to a GELLO nickname in the teleop config."""
    path = Path(GELLO_TELEOP_CONFIG)
    path.parent.mkdir(parents=True, exist_ok=True)
    mapping = load_role_map()
    mapping[role] = nickname
    with open(path, "w") as f:
        json.dump(mapping, f, indent=2)


def load_gello_for_role(role: str) -> GelloDeviceConfig:
    """Resolve a role ('left'/'right') to its device config via the role map."""
    mapping = load_role_map()
    nickname = mapping.get(role)
    if nickname is None:
        raise FileNotFoundError(
            f"No GELLO assigned to role '{role}' in {GELLO_TELEOP_CONFIG}. "
            f"Run `rd calibrate_gello --side {role} --nickname <name>` first."
        )
    return load_device_config(nickname)


# ---------------------------------------------------------------------------
# Leader adapter
# ---------------------------------------------------------------------------


class GelloLeaderRobot:
    """Read-only GELLO arm adapted to the ``YAMLeaderRobot`` surface.

    ``get_info`` returns ``(qpos[6] + gripper, io_inputs)`` like the YAM leader, but
    ``io_inputs`` is always neutral (a GELLO has no buttons) and the command/gain
    methods are no-ops, so the controller's pause/teleop/e-stop paths can call them
    safely against a device that cannot be driven.
    """

    _NEUTRAL_IO = np.zeros(2, dtype=float)

    def __init__(self, arm, gripper_invert: bool = True):
        # arm: raiden.control.gello.driver.GelloDynamixelArm
        self._arm = arm
        self._gripper_invert = gripper_invert
        # The controller reaches into leader._robot for close()/hold commands; point
        # it at self so those calls resolve to our no-op command + real close.
        self._robot = self

    def arm_and_follower_gripper(self) -> Tuple[np.ndarray, float]:
        """Return (arm_q[6], gripper in follower convention).

        The driver reports the trigger as 0=released, 1=squeezed. The YAM follower
        uses 1=open, 0=closed, so when ``gripper_invert`` is set we map squeeze→0
        (closed), matching how ``YAMLeaderRobot.get_info`` inverts its encoder.
        """
        arm_q, gripper = self._arm.get_arm_and_gripper()
        if self._gripper_invert:
            gripper = 1.0 - gripper
        return arm_q, gripper

    def get_info(self) -> Tuple[np.ndarray, np.ndarray]:
        arm_q, gripper = self.arm_and_follower_gripper()
        return np.concatenate([arm_q, [gripper]]), self._NEUTRAL_IO.copy()

    def get_encoder_io(self, encoder_idx: int) -> np.ndarray:
        return self._NEUTRAL_IO.copy()

    def get_joint_pos(self) -> np.ndarray:
        arm_q, _ = self._arm.get_arm_and_gripper()
        return arm_q

    def command_joint_pos(self, joint_pos: np.ndarray) -> None:
        """No-op: a passive GELLO cannot be commanded."""

    def update_kp_kd(self, kp: np.ndarray, kd: np.ndarray) -> None:
        """No-op: a passive GELLO has no controllable gains."""

    def close(self) -> None:
        self._arm.close()


def open_gello_leader(cfg: GelloDeviceConfig, real: bool = True) -> GelloLeaderRobot:
    """Open the Dynamixel device for *cfg* and wrap it as a leader adapter."""
    from raiden.control.gello.driver import GelloDynamixelArm

    arm = GelloDynamixelArm(
        joint_ids=cfg.joint_ids,
        joint_offsets=cfg.joint_offsets,
        joint_signs=cfg.joint_signs,
        port=cfg.port,
        baudrate=cfg.baudrate,
        gripper_config=cfg.gripper_config,
        real=real,
    )
    return GelloLeaderRobot(arm, gripper_invert=cfg.gripper_invert)


# ---------------------------------------------------------------------------
# Teleop interface
# ---------------------------------------------------------------------------


class GelloInterface(TeleopInterface):
    """Passive GELLO leader → YAM follower teleoperation (``control="gello"``).

    Drives one or both followers from a GELLO per side. ``uses_leaders`` is False so
    the controller does NOT initialise a CAN leader — this interface opens each GELLO
    itself in :meth:`setup` and assigns it as ``leader_l``/``leader_r``. With two
    sides it's bimanual; the per-side engage gate and the controller's per-side teleop
    loop + safety guard apply independently to each arm.
    """

    def __init__(self, sides: Sequence[str] = ("left",)):
        sides = list(sides)
        assert sides, "GelloInterface needs at least one side"
        for s in sides:
            assert s in ("left", "right"), f"invalid side: {s}"
        # Preserve a stable left-before-right order for prompts/engage.
        self._sides: List[str] = [s for s in ("left", "right") if s in sides]
        self._leaders: dict[str, GelloLeaderRobot] = {}

    @property
    def name(self) -> str:
        return "gello"

    @property
    def uses_leaders(self) -> bool:
        # False: no CAN leader init, and start/stop use keyboard/footpedal (not
        # leader buttons). We attach the GELLO leader ourselves in setup().
        return False

    # ------------------------------------------------------------------
    # Session-level lifecycle (footpedal) — identical to YAM/SpaceMouse
    # ------------------------------------------------------------------

    def open(self) -> None:
        self._pedal_trigger = threading.Event()
        self._pedal_success = threading.Event()
        self._pedal_failure = threading.Event()
        self._footpedal = try_open_footpedal()
        if self._footpedal is not None:

            def _cb(code: int) -> None:
                if code == PEDAL_LEFT:
                    rc = getattr(self, "_recording_controller", None)
                    if rc is not None:
                        rc.soft_pause()
                    else:
                        self._pedal_trigger.set()
                elif code == PEDAL_MIDDLE:
                    self._pedal_success.set()
                elif code == PEDAL_RIGHT:
                    self._pedal_failure.set()

            self._footpedal.on_press(_cb)
            self._footpedal.start()
            print(
                "  ✓ FootPedal ready: left=trigger/pause  middle=success  right=failure"
            )

    def close(self) -> None:
        if getattr(self, "_footpedal", None) is not None:
            self._footpedal.close()
            self._footpedal = None
        # The controller closes leader._robot during shutdown; only close here if
        # it was never attached to a controller.
        if not getattr(self, "_attached", False):
            for leader in self._leaders.values():
                leader.close()
        self._leaders = {}

    # ------------------------------------------------------------------
    # Episode-level lifecycle
    # ------------------------------------------------------------------

    @staticmethod
    def _follower_for_side(robot_controller, side: str):
        return (
            robot_controller.follower_l
            if side == "left"
            else robot_controller.follower_r
        )

    def setup(self, robot_controller) -> None:
        """Open each side's GELLO and attach it as the controller's leader.

        Fails fast if any active side's role/config is missing or the device can't
        open — a bimanual command must not silently degrade to one arm.
        """
        # Recorder calls setup() per episode; close any leaders left from a prior one.
        for leader in self._leaders.values():
            leader.close()
        self._leaders = {}

        for side in self._sides:
            try:
                cfg = load_gello_for_role(side)
            except FileNotFoundError as e:
                raise RuntimeError(
                    f"No GELLO configured for the {side} arm: {e} "
                    f"Run `rd calibrate_gello --side {side}`"
                    + (
                        ", or teleop the left arm alone with `--arms single`."
                        if side == "right"
                        else "."
                    )
                ) from e
            print(f"  Opening GELLO '{cfg.nickname}' for {side} arm on {cfg.port} ...")
            leader = open_gello_leader(cfg)
            self._leaders[side] = leader
            if side == "left":
                robot_controller.leader_l = leader
            else:
                robot_controller.leader_r = leader

        self._attached = True
        # The read-only leader's stream guards, applied by the leader loop.
        robot_controller.leader_filter = LeaderStreamGuard()

    def start(self, robot_controller) -> None:
        if not self._engage(robot_controller):
            raise RuntimeError("GELLO engage handshake aborted")
        robot_controller.start_teleoperation()

    def stop(self, robot_controller) -> None:
        robot_controller.stop_teleoperation()

    def _engage(self, robot_controller) -> bool:
        """Match-or-refuse handshake before streaming (all active sides together).

        Re-prompts until EVERY active side's GELLO is within
        ``_GELLO_ENGAGE_MAX_DELTA`` of its follower at the same time, then eases all
        followers onto their GELLO pose concurrently and seeds the per-side guard's
        "last commanded" so the first streamed step has ~zero delta. Returns False if
        the operator aborts (Ctrl-C).
        """
        from raiden.robot.controller import FOLLOWER_HOME_POS, smooth_move_joints

        followers = {}
        for side in self._sides:
            follower = self._follower_for_side(robot_controller, side)
            if follower is None or side not in self._leaders:
                raise RuntimeError(f"No follower/GELLO for side '{side}'")
            followers[side] = follower

        label = "+".join(self._sides)

        # Home-at-launch re-centering: a Dynamixel reads absolute position modulo one
        # turn, so between sessions/replugs a joint can land a whole ±2π away. Ask the
        # operator to park each GELLO at the follower home pose, then snap offsets by
        # whole turns so home reads as home. Whole turns only — a genuine half-turn
        # miscalibration stays visible (and the engage gate below will catch it).
        home_arm = np.asarray(FOLLOWER_HOME_POS[:6], dtype=float)
        print("\n" + "=" * 60)
        print(f"  GELLO HOME ({label}) — hold each GELLO at the follower home pose")
        print("=" * 60)
        input("  Park the GELLO(s) at home, then press Enter to re-center... ")
        for side in self._sides:
            self._leaders[side]._arm.recenter_to_home(home_arm)

        print("\n" + "=" * 60)
        print(f"  GELLO ENGAGE ({label}) — move each GELLO to match its follower")
        print("=" * 60)

        # Gate: loop until all sides are simultaneously in range.
        while True:
            targets = {}
            statuses = []
            all_ok = True
            for side in self._sides:
                follower_arm = followers[side].get_joint_pos()[:6]
                gello_arm, gello_grip = self._leaders[side].arm_and_follower_gripper()
                delta = np.abs(gello_arm - follower_arm)
                max_delta = float(delta.max())
                targets[side] = np.append(
                    gello_arm, float(np.clip(gello_grip, 0.0, 1.0))
                )
                if max_delta <= _GELLO_ENGAGE_MAX_DELTA:
                    statuses.append(f"{side}: OK")
                else:
                    all_ok = False
                    j = int(delta.argmax())
                    statuses.append(f"{side}: too far (joint {j}: {max_delta:.3f} rad)")
            if all_ok:
                break
            print(
                f"  Not ready — {' | '.join(statuses)}  "
                f"[limit {_GELLO_ENGAGE_MAX_DELTA:.2f} rad, Ctrl-C aborts]"
            )
            time.sleep(0.5)

        # Ease all followers onto their GELLO pose at once.
        print(f"  All within range — easing follower(s) on ({label}) ...")
        threads = []
        for side in self._sides:
            t = threading.Thread(
                target=smooth_move_joints,
                args=(followers[side], targets[side]),
                kwargs={"time_interval_s": 1.0, "steps": 100},
            )
            t.start()
            threads.append(t)
        for t in threads:
            t.join()
        for side in self._sides:
            robot_controller._last_commanded_pos[side] = targets[side]
        print("  ✓ Engaged.\n")
        return True

    # ------------------------------------------------------------------
    # Polling — footpedal + keyboard (no leader buttons)
    # ------------------------------------------------------------------

    def poll(self, robot_controller) -> bool:
        trigger = getattr(self, "_pedal_trigger", None)
        if trigger is not None and trigger.is_set():
            trigger.clear()
            return True
        return False

    def poll_success(self, robot_controller) -> bool:
        ev = getattr(self, "_pedal_success", None)
        if ev is not None and ev.is_set():
            ev.clear()
            return True
        return False

    def poll_failure(self, robot_controller) -> bool:
        ev = getattr(self, "_pedal_failure", None)
        if ev is not None and ev.is_set():
            ev.clear()
            return True
        return False

    @property
    def banner(self) -> str:
        return (
            "\n" + "=" * 60 + "\n"
            f"  GELLO TELEOPERATION ACTIVE ({'+'.join(self._sides)} arm)\n"
            + "="
            * 60
            + "\n\n"
            "  Move the GELLO; the follower tracks it (slew-limited).\n"
            "  A large/abrupt jump triggers a safety stop and return-to-home.\n"
            "  Press Enter or left pedal to STOP, Ctrl+C for EMERGENCY STOP.\n\n"
            + "=" * 60
            + "\n"
        )
