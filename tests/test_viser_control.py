"""``--control viser``: IK frames registered against a backend's view, and the teleop pad turned into goals and events."""

import time
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from raiden.control import build_interface
from raiden.control.viser import ViserInterface, register_frames
from raiden.hardware import HardwareBackend


def _pose(rotvec, position):
    T = np.eye(4)
    T[:3, :3] = Rotation.from_rotvec(rotvec).as_matrix()
    T[:3, 3] = position
    return T


def _fk(q):
    """A toy arm: any smooth map from six joints to a pose."""
    return _pose([q[3], q[4], q[5]], [0.3 + 0.1 * q[0], 0.1 * q[1], 0.2 + 0.1 * q[2]])


class RegisterFramesTest(unittest.TestCase):
    def test_recovers_base_and_tool_offsets(self):
        base = _pose([0, 0, np.pi / 2], [-0.3, -0.58, 0.76])
        tool = _pose([0, 0, 0], [0.0, 0.0, 0.145])
        got_base, got_tool = register_frames(_fk, lambda q: base @ _fk(q) @ tool)
        np.testing.assert_allclose(got_base, base, atol=1e-9)
        np.testing.assert_allclose(got_tool, tool, atol=1e-9)

    def test_refuses_models_that_disagree(self):
        twisted = _pose([0.3, 0, 0], [0, 0, 0])
        with self.assertRaises(RuntimeError):
            register_frames(
                _fk, lambda q: _fk(q) @ twisted @ _pose([0, 0, q[0]], [0, 0, 0])
            )


class FakePad:
    """The teleop-pad protocol (HardwareBackend.teleop_pad), driven by the test."""

    def __init__(self, sides):
        self.poses = {s: [np.eye(4), 0, False] for s in sides}
        self.grip = {}
        self.events = {"trigger": 0, "success": 0, "failure": 0, "home": 0}
        self.shown = {}

    def enable(self, sides):
        pass

    def disable(self):
        pass

    def state(self):
        return {
            "poses": {s: tuple(v) for s, v in self.poses.items()},
            "grip": dict(self.grip),
            "events": dict(self.events),
        }

    def show(self, side, pose):
        self.shown[side] = np.asarray(pose)

    def set_grip(self, side, value):
        self.grip[side] = value

    def drag(self, side, pose):
        self.poses[side][0] = pose
        self.poses[side][1] += 1


class PadLogicTest(unittest.TestCase):
    def _interface(self, pad):
        ui = ViserInterface()
        ui._pad, ui._sides = pad, ("left",)
        ui._frames = {"left": (np.eye(4), np.eye(4))}
        ui._goal = {"left": np.eye(4)}
        ui._grip = {"left": 1.0}
        ui._version = {"left": 0}
        ui._counts = dict(pad.events)
        return ui

    def _run(self, ui, seconds):
        import threading

        thread = threading.Thread(target=ui._poll_pad, daemon=True)
        thread.start()
        time.sleep(seconds)
        ui._stop.set()
        thread.join(timeout=1)

    def test_build_interface(self):
        self.assertIsInstance(build_interface("viser"), ViserInterface)

    def test_drag_becomes_the_goal_and_slider_the_gripper(self):
        pad = FakePad(("left",))
        ui = self._interface(pad)
        target = _pose([0, 0, 0.2], [0.4, 0.0, 0.3])
        pad.drag("left", target)
        pad.grip["left"] = 1.4  # clamped to [0, 1]
        ui.reached("left", target)
        self._run(ui, 0.2)
        np.testing.assert_allclose(ui.goal("left"), target)
        self.assertEqual(ui.gripper("left"), 1.0)

    def test_buttons_are_pedal_events_once_each(self):
        pad = FakePad(("left",))
        ui = self._interface(pad)
        pad.events["trigger"] += 1
        pad.events["success"] += 1
        self._run(ui, 0.2)
        self.assertTrue(ui.poll(None))
        self.assertFalse(ui.poll(None))
        self.assertTrue(ui.poll_success(None))
        self.assertFalse(ui.poll_failure(None))

    def test_unreachable_target_is_given_up(self):
        pad = FakePad(("left",))
        ui = self._interface(pad)
        ui.GIVE_UP_S = 0.3
        far = _pose([0, 0, 0], [2.0, 0, 0])
        pad.drag("left", far)
        ui.reached("left", np.eye(4))  # the IK stopped short
        arm = _pose([0, 0, 0], [0.01, 0, 0])
        ui._measured = lambda side: arm
        resynced = []
        ui._rc = type(
            "RC", (), {"resync_pose_teleop": lambda self, s: resynced.append(s)}
        )()
        self._run(ui, 1.0)
        # held where the arm is: no goal, the IK restarted from the measured joints
        self.assertIsNone(ui.goal("left"))
        self.assertIn("left", resynced)
        np.testing.assert_allclose(pad.shown["left"], arm)


class PoseLoopTest(unittest.TestCase):
    """RobotController's pose-teleop loop with a fake IK (no JIT, no hardware)."""

    def _controller(self, measured):
        import threading

        from raiden.robot.controller import RobotController

        calls = []

        class Robot:
            def forward_kinematics(self, q):
                return np.tile([1.0, 0, 0, 0, 0, 0, 0], (7, 1))  # identity wxyz_xyz

        def step(**kw):
            calls.append(kw)
            return kw["cfg"], None

        class Follower:
            def __init__(self):
                self.q, self.cmds = np.asarray(measured, float), []

            def get_joint_pos(self):
                return self.q.copy()

            def command_joint_pos(self, q):
                self.cmds.append(np.asarray(q, float))

        rc = RobotController.__new__(RobotController)
        rc.follower_l, rc.follower_r = Follower(), None
        rc._pause_until, rc._session_estop_event = 0.0, threading.Event()
        rc._last_commanded_pos = {}
        rc._prewarmed_ik = {"left": (Robot(), 0, step)}
        return rc, calls

    def test_no_goal_holds_and_resync_takes_the_measured_joints(self):
        rc, calls = self._controller([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 1.0])
        source = type(
            "S",
            (),
            {
                "goal": lambda self, s: None,
                "gripper": lambda self, s: None,
                "reached": lambda self, s, p: None,
            },
        )()
        rc.start_pose_teleop(source, dt=0.005)

        def wait_for(cond, timeout=10.0):  # the first tick also starts JAX
            end = time.monotonic() + timeout
            while not cond() and time.monotonic() < end:
                time.sleep(0.01)
            return cond()

        try:
            self.assertTrue(wait_for(lambda: len(rc.follower_l.cmds) > 5))
            self.assertEqual(calls, [])  # no goal: no IK steps
            np.testing.assert_allclose(
                rc.follower_l.cmds[-1][:6], [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
            )
            rc.follower_l.q[:6] = [
                0.0,
                0.5,
                0.5,
                0.0,
                0.0,
                0.0,
            ]  # the arm moved (contact)
            rc.resync_pose_teleop("left")
            self.assertTrue(
                wait_for(
                    lambda: np.allclose(
                        rc.follower_l.cmds[-1][:6], [0.0, 0.5, 0.5, 0.0, 0.0, 0.0]
                    )
                )
            )
            self.assertEqual(calls, [])
        finally:
            rc.stop_pose_teleop()


class BackendHooksTest(unittest.TestCase):
    def test_a_station_has_no_pad(self):
        self.assertIsNone(HardwareBackend().teleop_pad())


if __name__ == "__main__":
    unittest.main()
