"""VR controller end-effector pose teleoperation."""

import threading
from typing import Tuple

import numpy as np

from raiden.control.base import TeleopInterface
from raiden.control.vr.teleop import VRTeleop
from raiden.robot.footpedal import (
    PEDAL_LEFT,
    PEDAL_MIDDLE,
    PEDAL_RIGHT,
    try_open_footpedal,
)

# The VR control loop's period (s); the IK is compiled for it.
_IK_DT = 0.01


class VRInterface(TeleopInterface):
    """EE pose control via VR hand controllers.

    Hold a controller's grip to move its arm with the hand, and pull the trigger
    to close the gripper. A (right) starts and stops recording; once A has
    stopped a take, X (left) marks it a success and Y (left) a failure, and Y
    mid-take ends it as a failure. The VR source is opened once per session,
    like the footpedal, and handed to each episode's controller.
    """

    def __init__(self, source_name: str = "quest", scale: float = 1.0):
        self._source_name = source_name
        self._scale = scale

    @property
    def name(self) -> str:
        return "vr"

    @property
    def waits_for_button_start(self) -> bool:
        return True

    @property
    def start_button(self) -> str:
        return "A on the right controller"

    @property
    def verdict_buttons(self) -> Tuple[str, str]:
        return ("X (left)", "Y (left)")

    # ------------------------------------------------------------------
    # Session-level lifecycle (VR source, footpedal)
    # ------------------------------------------------------------------

    def open(self) -> None:
        from raiden.control.vr.source import open_vr_source

        self._source = open_vr_source(self._source_name)
        self._last_buttons: dict = {}
        print(f"  ✓ VR source ready: {self._source_name}")

        # Compile the IK now, before any arm's motor threads start: compiling
        # holds the GIL for seconds, long enough for the motors' CAN watchdog
        # to fire ("loss communication"). Every episode reuses it.
        from raiden.control.vr.teleop import _fk_grasp
        from raiden.robot.controller import _setup_pyroki

        print("  - Compiling the IK before the arms start...", flush=True)
        self._ik = _setup_pyroki(_IK_DT)
        pk_robot, link6_idx, _ = self._ik
        _fk_grasp(pk_robot, link6_idx, np.zeros(6))  # its FK compiles on first use too
        print("  ✓ IK compiled")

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
        if getattr(self, "_source", None) is not None:
            self._source.close()
            self._source = None

    # ------------------------------------------------------------------
    # Episode-level lifecycle
    # ------------------------------------------------------------------

    def setup(self, robot_controller) -> None:
        self._teleop = VRTeleop(robot_controller)
        self._teleop.attach(self._source, ik=self._ik)  # compiled in open()

    def start(self, robot_controller) -> None:
        self._teleop.start(scale=self._scale, dt=_IK_DT)

    def stop(self, robot_controller) -> None:
        if getattr(self, "_teleop", None) is not None:
            self._teleop.stop()

    # ------------------------------------------------------------------
    # Polling
    # ------------------------------------------------------------------

    def _pressed(self, side: str, button: str) -> bool:
        """Rising edge of a controller's ``primary`` / ``secondary`` button."""
        source = getattr(self, "_source", None)
        if source is None:
            return False
        hand = source.read(side)
        current = hand is not None and bool(getattr(hand, button))
        previous = self._last_buttons.get((side, button), False)
        self._last_buttons[(side, button)] = current
        return current and not previous

    def _recording(self) -> bool:
        return getattr(self, "_recording_controller", None) is not None

    def poll(self, robot_controller) -> bool:
        if self._pressed("right", "primary"):  # A
            return True
        trigger = getattr(self, "_pedal_trigger", None)
        if trigger is not None and trigger.is_set():
            trigger.clear()
            return True
        return False

    def poll_success(self, robot_controller) -> bool:
        # X only judges a take that has stopped, so a thumb resting on X cannot
        # save a partial take as a success. X's edge is tracked mid-take too: a
        # press held from then on does not count.
        x = self._pressed("left", "primary")
        if x and not self._recording():
            return True
        ev = getattr(self, "_pedal_success", None)
        if ev is not None and ev.is_set():
            ev.clear()
            return True
        return False

    def poll_failure(self, robot_controller) -> bool:
        # Y mid-take ends it as a failure, as a leader arm's failure button does.
        if self._pressed("left", "secondary"):  # Y
            return True
        ev = getattr(self, "_pedal_failure", None)
        if ev is not None and ev.is_set():
            ev.clear()
            return True
        return False

    @property
    def banner(self) -> str:
        return (
            "\n" + "=" * 60 + "\n"
            "  VR TELEOPERATION ACTIVE\n" + "=" * 60 + "\n\n"
            "  Hold a controller's grip to move its arm, release to reposition\n"
            "  Pull the trigger while gripping to close the gripper\n"
            "  Press A on the right controller to return ALL arms to home\n"
            "  Press Ctrl+C for EMERGENCY STOP (stops all motion immediately)\n\n"
            + "=" * 60
            + "\n"
        )
