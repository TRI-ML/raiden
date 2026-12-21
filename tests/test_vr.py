"""VR teleop: hand controllers through the clutch and J-PARSE IK to follower commands."""

import importlib.util
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from scipy.spatial.transform import Rotation

from raiden.hardware import HardwareBackend, registry

HAS_STATION_STACK = all(
    importlib.util.find_spec(name) for name in ("i2rt", "jax", "pyroki", "cv2")
)

# A posture with the gripper out in front of the base, clear of singularities.
START = (0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0)
# Where the operator's hands are (station frame) when a test starts.
HAND = (0.3, 0.2, 1.0)
HAND_TURN = (0.3, -0.2, 1.0)


def pose(position=(0.0, 0.0, 0.0), rotvec=(0.0, 0.0, 0.0)) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = Rotation.from_rotvec(rotvec).as_matrix()
    T[:3, 3] = position
    return T


def angle(R_a: np.ndarray, R_b: np.ndarray) -> float:
    return float(Rotation.from_matrix(R_a @ R_b.T).magnitude())


class ScriptedSource:
    """Both controllers, as the test sets them.

    Duck-typed rather than a VRSource: the controller only calls ``read``, and
    ``open_vr_source`` must refuse it.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._hands = {}
        self.closed = False

    def set(self, side, **state):
        from raiden.control.vr.source import HandState

        with self._lock:
            self._hands[side] = HandState(**state)

    def drop(self, side):
        with self._lock:
            self._hands.pop(side, None)

    def read(self, side):
        with self._lock:
            return self._hands.get(side)

    def close(self):
        self.closed = True


class FakeFollower:
    """A follower that is wherever it was last commanded, unless it is blocked."""

    def __init__(self, joints=START):
        self._lock = threading.Lock()
        self._joints = np.array(joints, dtype=float)
        self.commands = []
        self.blocked = False

    def update_kp_kd(self, kp, kd):
        pass

    def get_joint_pos(self):
        with self._lock:
            return self._joints.copy()

    def command_joint_pos(self, joint_pos):
        with self._lock:
            self.commands.append(np.array(joint_pos, dtype=float))
            if not self.blocked:
                self._joints = np.array(joint_pos, dtype=float)

    def close(self):
        pass


class FollowerBackend(HardwareBackend):
    name = "fake"
    capabilities = frozenset()
    data_namespace = "fake"

    def __init__(self):
        self.followers = {}

    def make_arm(self, *, role, side, channel, gripper_type):
        self.followers[side] = FakeFollower()
        return self.followers[side]


@unittest.skipUnless(HAS_STATION_STACK, "Install the station dependencies")
class TargetPoseTest(unittest.TestCase):
    def test_the_grasp_point_moves_as_far_as_the_hand_and_turns_with_it(self):
        from raiden.control.vr.teleop import vr_to_target_pose

        hand_anchor = pose(HAND, HAND_TURN)
        grasp_anchor = pose((0.4, 0.0, 0.3), (np.pi, 0.0, 0.0))
        turn = Rotation.from_rotvec((0.0, 0.2, 0.3)).as_matrix()
        hand = hand_anchor.copy()
        hand[:3, 3] += (0.03, -0.02, 0.05)
        hand[:3, :3] = turn @ hand[:3, :3]  # turned about its own position
        target = vr_to_target_pose(hand, hand_anchor, grasp_anchor, grasp_anchor)
        np.testing.assert_allclose(target[:3, 3], (0.43, -0.02, 0.35), atol=1e-12)
        np.testing.assert_allclose(
            target[:3, :3], turn @ grasp_anchor[:3, :3], atol=1e-12
        )
        same = vr_to_target_pose(hand_anchor, hand_anchor, grasp_anchor, grasp_anchor)
        np.testing.assert_allclose(same, grasp_anchor, atol=1e-12)

    def test_scale_shrinks_the_motion_not_the_turn(self):
        from raiden.control.vr.teleop import vr_to_target_pose

        hand_anchor, grasp_anchor = pose(HAND, HAND_TURN), pose((0.4, 0.0, 0.3))
        hand = pose(np.add(HAND, (0.1, 0.0, 0.0)), (0.0, 0.0, 0.3))
        hand[:3, :3] = hand[:3, :3] @ hand_anchor[:3, :3]
        target = vr_to_target_pose(
            hand, hand_anchor, grasp_anchor, grasp_anchor, scale=0.5
        )
        np.testing.assert_allclose(target[:3, 3], (0.45, 0.0, 0.3), atol=1e-12)
        self.assertAlmostEqual(angle(target[:3, :3], grasp_anchor[:3, :3]), 0.3)

    def test_a_far_target_is_kept_a_lead_away_in_the_same_direction(self):
        from raiden.control.vr.teleop import (
            _VR_MAX_LEAD_M,
            _VR_MAX_LEAD_RAD,
            vr_to_target_pose,
        )

        hand_anchor, grasp_anchor = pose(HAND), pose((0.4, 0.0, 0.3))
        hand = pose(np.add(HAND, (0.0, 0.6, 0.8)), (0.0, 0.0, 2.0))  # 1 m, 2 rad
        target = vr_to_target_pose(hand, hand_anchor, grasp_anchor, grasp_anchor)
        offset = target[:3, 3] - grasp_anchor[:3, 3]
        self.assertAlmostEqual(np.linalg.norm(offset), _VR_MAX_LEAD_M)
        np.testing.assert_allclose(offset / _VR_MAX_LEAD_M, (0.0, 0.6, 0.8))
        turn = Rotation.from_matrix(target[:3, :3] @ grasp_anchor[:3, :3].T)
        np.testing.assert_allclose(turn.as_rotvec(), (0.0, 0.0, _VR_MAX_LEAD_RAD))

    def test_the_hand_moves_the_point_between_the_fin_ray_fingertips(self):
        """Between the Fin-Ray fingertips, not the flange: within 5 mm of the tips."""
        import mujoco

        from raiden import _xml_paths
        from raiden.control.vr.teleop import _T_TCP_TO_GRASP

        model = mujoco.MjModel.from_xml_path(_xml_paths.get_yam_4310_finray_xml_path())
        data = mujoco.MjData(model)
        mujoco.mj_kinematics(model, data)
        tcp = model.site("tcp_site").id
        R, p = data.site_xmat[tcp].reshape(3, 3), data.site_xpos[tcp]
        along = []  # each Fin-Ray finger's span along the gripper axis
        for g in range(model.ngeom):
            if not model.geom(g).name.endswith("_finray_mated"):
                continue
            mesh = model.geom_dataid[g]
            start = model.mesh_vertadr[mesh]
            vertices = model.mesh_vert[start : start + model.mesh_vertnum[mesh]]
            world = vertices @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g]
            along.append(((world - p) @ R)[:, 2])
        self.assertEqual(len(along), 2)
        pivot = _T_TCP_TO_GRASP[:3, 3]
        np.testing.assert_allclose(pivot[:2], 0.0)  # on the gripper axis
        tips = min(a.max() for a in along)
        self.assertLess(pivot[2], tips)
        self.assertGreater(pivot[2], tips - 0.005)
        self.assertGreater(pivot[2], max(a.min() for a in along))  # between them

    def test_the_grasp_point_follows_the_gripper(self):
        """The station's gripper sets it: Fin-Ray by default, i2rt's grasp_site with the stock jaws."""
        from raiden.control.vr.teleop import (
            _T_LINK6_TO_GRASP,
            _T_TCP_TO_GRASP,
            VRTeleop,
            grasp_point_transforms,
        )

        stock, _, _ = grasp_point_transforms("linear_4310")
        np.testing.assert_allclose(stock[:3, 3], (0.0, 0.0, 0.1347))
        np.testing.assert_allclose(_T_TCP_TO_GRASP[:3, 3], (0.0, 0.0, 0.1447))
        controller = mock.MagicMock()
        with mock.patch.dict("os.environ", {"RAIDEN_GRIPPER": "finray"}):
            np.testing.assert_array_equal(
                VRTeleop(controller)._T_link6_to_grasp, _T_LINK6_TO_GRASP
            )
        with mock.patch.dict("os.environ", {"RAIDEN_GRIPPER": "linear_4310"}):
            T = VRTeleop(controller)._T_link6_to_grasp
        np.testing.assert_allclose(T, grasp_point_transforms("linear_4310")[1])
        with self.assertRaises(ValueError):
            grasp_point_transforms("crank_4310")


@unittest.skipUnless(HAS_STATION_STACK, "Install the station dependencies")
class SourcesTest(unittest.TestCase):
    def installed(self, factory):
        from raiden.control.vr import source as vr

        entry = mock.MagicMock(value="tests:factory")
        entry.load.return_value = factory
        return mock.patch.object(
            vr, "available_sources", return_value={"scripted": entry}
        )

    def test_unknown_sources_and_other_objects_explain_themselves(self):
        from raiden.control.vr.source import VRSourceUnavailable, open_vr_source

        with self.installed(ScriptedSource):
            with self.assertRaisesRegex(
                VRSourceUnavailable, "available: quest, scripted"
            ):
                open_vr_source("missing")
            with self.assertRaisesRegex(TypeError, "VRSource"):
                open_vr_source("scripted")  # duck-typed, not a VRSource


@unittest.skipUnless(HAS_STATION_STACK, "Install the station dependencies")
class InterfaceTest(unittest.TestCase):
    # What _setup_pyroki returns: (pk_robot, link6_idx, step_jit).
    IK = (mock.sentinel.pk_robot, 6, mock.sentinel.step_jit)

    def opened(self):
        from raiden.control.vr import interface as vr

        source = ScriptedSource()
        opener = mock.patch(
            "raiden.control.vr.source.open_vr_source", return_value=source
        )
        pedal = mock.patch.object(vr, "try_open_footpedal", return_value=None)
        ik = mock.patch("raiden.robot.controller._setup_pyroki", return_value=self.IK)
        fk = mock.patch("raiden.control.vr.teleop._fk_grasp")
        # Each controller the tests pass in carries its VR teleop as
        # ``controller.vr`` (a MagicMock child), so setup/start/stop show there.
        teleop = mock.patch.object(vr, "VRTeleop", side_effect=lambda rc: rc.vr)
        teleop.start()
        self.addCleanup(teleop.stop)
        with opener as open_vr_source, pedal, ik as setup_ik, fk as fk_grasp:
            interface = vr.VRInterface(source_name="scripted", scale=0.5)
            interface.open()
        open_vr_source.assert_called_once_with("scripted")
        # Compiled before any arm starts: compiling holds the GIL, and the
        # motors' CAN watchdog fires if their threads stall that long.
        setup_ik.assert_called_once_with(0.01)
        robot, link6, q = fk_grasp.call_args.args
        self.assertEqual((robot, link6), self.IK[:2])
        np.testing.assert_array_equal(q, np.zeros(6))
        self.addCleanup(interface.close)
        return interface, source

    def test_vr_mode_builds_a_vr_interface_without_leaders(self):
        from raiden.control import VRInterface, build_interface

        interface = build_interface("vr", vr_source="scripted", vr_scale=0.5)
        self.assertIsInstance(interface, VRInterface)
        self.assertEqual(interface.name, "vr")
        self.assertFalse(interface.uses_leaders)
        self.assertTrue(interface.waits_for_button_start)
        self.assertFalse(interface.supports_verdict_button)  # no leader buttons
        self.assertEqual(interface.start_button, "A on the right controller")

    def test_teleop_and_record_take_vr_mode(self):
        import tyro

        from raiden.cli import RecordCommand, TeleopCommand

        for command in (TeleopCommand, RecordCommand):
            parsed = tyro.cli(
                command,
                args=[
                    "--control",
                    "vr",
                    "--vr-source",
                    "scripted",
                    "--vr-scale",
                    "0.5",
                ],
            )
            self.assertEqual(
                (parsed.control, parsed.vr_source, parsed.vr_scale),
                ("vr", "scripted", 0.5),
            )

    def test_the_source_opens_once_per_session_and_reaches_every_episode(self):
        interface, source = self.opened()
        for _ in range(2):  # rd record builds a controller per episode
            controller = mock.MagicMock()
            interface.setup(controller)
            interface.start(controller)
            interface.stop(controller)
            controller.warmup_spacemouse_ik.assert_not_called()  # compiled already
            controller.vr.attach.assert_called_once_with(source, ik=self.IK)
            controller.vr.start.assert_called_once_with(scale=0.5, dt=0.01)
            controller.vr.stop.assert_called_once_with()
        interface.close()
        self.assertTrue(source.closed)

    def test_a_toggles_recording_and_x_and_y_mark_the_verdict(self):
        interface, source = self.opened()
        controller = mock.MagicMock()
        polls = []
        for primary in (True, True, False, True):  # press, hold, release, press
            source.set("right", primary=primary)
            polls.append(interface.poll(controller))
        self.assertEqual(polls, [True, False, False, True])

        self.assertFalse(interface.poll_success(controller))
        source.set("left", primary=True)  # X
        self.assertTrue(interface.poll_success(controller))
        self.assertFalse(interface.poll_failure(controller))
        source.set("left", secondary=True)  # Y, X released
        self.assertTrue(interface.poll_failure(controller))
        self.assertFalse(interface.poll_success(controller))
        source.drop("left")  # no controller: no presses
        self.assertFalse(interface.poll_failure(controller))

    def test_mid_take_x_is_ignored_and_y_fails_the_take(self):
        interface, source = self.opened()
        controller = mock.MagicMock()
        interface.set_active_recording(controller)
        source.set("left", primary=True)  # X: a thumb resting on it
        self.assertFalse(interface.poll_success(controller))
        source.set("left", primary=True, secondary=True)  # Y, as the leader's button
        self.assertTrue(interface.poll_failure(controller))

        interface.set_active_recording(None)  # the take stopped
        self.assertFalse(interface.poll_success(controller))  # X held: no new press
        source.set("left")
        self.assertFalse(interface.poll_success(controller))
        source.set("left", primary=True)
        self.assertTrue(interface.poll_success(controller))


class ControlLoopTest(unittest.TestCase):
    """The loop runs in real time against fake followers; waits are generous."""

    # p_right = RIGHT_FROM_LEFT @ p_left: the right base 0.61 m along the left
    # base's -y, turned a quarter turn (a made-up station; any rigid one works).
    RIGHT_FROM_LEFT = pose((0.0, -0.61, 0.0), (0.0, 0.0, np.pi / 2))

    @classmethod
    def setUpClass(cls):
        from raiden.robot.controller import _setup_pyroki

        ik = _setup_pyroki(0.01)  # shared by both arms, as the JIT step is
        cls.prewarmed = {"right": ik, "left": ik}

    def setUp(self):
        from raiden.robot.controller import RobotController

        self.backend = FollowerBackend()
        registry._active = self.backend
        self.addCleanup(setattr, registry, "_active", None)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.calibration = Path(tmp.name) / "calibration_results.json"
        self.calibration.write_text(
            json.dumps(
                {
                    "bimanual_transform": {
                        "right_base_to_left_base": self.RIGHT_FROM_LEFT.tolist()
                    }
                }
            )
        )
        self.controller = RobotController(use_right_leader=False, use_left_leader=False)
        self.controller.initialize_robots()
        self.source = ScriptedSource()
        calibration = mock.patch(
            "raiden._config.CALIBRATION_FILE", str(self.calibration)
        )
        calibration.start()
        self.addCleanup(calibration.stop)
        from raiden.control.vr.teleop import VRTeleop

        self.vr = VRTeleop(self.controller)
        self.vr.attach(self.source, ik=self.prewarmed["left"])
        self.addCleanup(self.vr.stop)

    def hold(self, side, offset=(0.0, 0.0, 0.0), turn=(0.0, 0.0, 0.0), **state):
        """Put ``side``'s controller at HAND + offset, turned in place by ``turn``."""
        T = pose(np.add(HAND, offset), HAND_TURN)
        T[:3, :3] = Rotation.from_rotvec(turn).as_matrix() @ T[:3, :3]
        self.source.set(side, pose=T, **{"grip": True, **state})

    def grasp(self, side) -> np.ndarray:
        """The grasp-point pose of ``side``'s follower, in its own base."""
        import jax.numpy as jnp
        import jaxlie

        from raiden.control.vr.teleop import _T_LINK6_TO_GRASP

        pk_robot, link6_idx, _ = self.prewarmed[side]
        q = self.backend.followers[side].get_joint_pos()[:6][::-1]
        T_link6 = jaxlie.SE3(pk_robot.forward_kinematics(jnp.asarray(q))[link6_idx])
        return np.array(T_link6.as_matrix()) @ _T_LINK6_TO_GRASP

    def settle(self, side, expected, timeout=5.0, tolerance=0.002):
        """Wait until ``side``'s grasp point is at ``expected`` (a position)."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if np.linalg.norm(self.grasp(side)[:3, 3] - expected) < tolerance:
                return
            time.sleep(0.02)
        np.testing.assert_allclose(self.grasp(side)[:3, 3], expected, atol=tolerance)

    def gripper(self, side, expected, timeout=3.0):
        """Wait until ``side``'s gripper is commanded to ``expected``."""
        follower = self.backend.followers[side]
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if abs(follower.get_joint_pos()[6] - expected) < 1e-9:
                return
            time.sleep(0.02)
        self.assertAlmostEqual(follower.get_joint_pos()[6], expected, places=9)

    def stays(self, side, seconds=0.3):
        """Assert ``side``'s follower holds still for ``seconds``.

        Starts a few loop periods late: a step the loop was already taking when
        the input changed does not count.
        """
        time.sleep(0.1)
        before = self.backend.followers[side].get_joint_pos()
        time.sleep(seconds)
        after = self.backend.followers[side].get_joint_pos()
        np.testing.assert_allclose(after, before, atol=1e-5)  # float32 IK noise

    def test_the_grasp_point_follows_the_hand_only_while_the_grip_is_held(self):
        start = self.grasp("left")[:3, 3]
        self.hold("left", grip=False)
        self.vr.start()
        self.hold("left", (0.05, 0.0, 0.0), grip=False)
        self.stays("left")

        self.hold("left", (0.05, 0.0, 0.0))  # grip here: nothing moves yet
        self.stays("left")
        self.hold("left", (0.05, 0.04, -0.03))
        self.settle("left", start + (0.0, 0.04, -0.03))

        self.hold("left", (0.3, -0.2, 0.2), grip=False)
        self.stays("left")

    def test_gripping_again_after_moving_the_hand_back_ratchets_without_a_jump(self):
        start = self.grasp("left")[:3, 3]
        self.hold("left")
        self.vr.start()
        self.hold("left", (0.0, 0.0, 0.04))
        self.settle("left", start + (0.0, 0.0, 0.04))
        self.hold("left", (0.0, 0.0, 0.04), grip=False)  # let go
        self.hold("left", grip=False)  # and move the hand back down
        self.stays("left")
        self.hold("left")  # grip again
        self.stays("left")
        self.hold("left", (0.0, 0.0, 0.04))
        self.settle("left", start + (0.0, 0.0, 0.08))

    def test_turning_the_hand_turns_the_gripper_about_what_it_holds(self):
        start = self.grasp("left")
        self.hold("left")
        self.vr.start()
        turn = (0.15, -0.1, 0.25)
        self.hold("left", turn=turn)
        expected = Rotation.from_rotvec(turn).as_matrix() @ start[:3, :3]
        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline:
            if angle(self.grasp("left")[:3, :3], expected) < 0.01:
                break
            time.sleep(0.05)
        self.assertLess(angle(self.grasp("left")[:3, :3], expected), 0.01)
        self.settle("left", start[:3, 3], tolerance=0.003)  # turned in place

    def test_the_right_hand_moves_the_right_arm_in_its_own_base(self):
        right, left = self.grasp("right")[:3, 3], self.grasp("left")[:3, 3]
        self.hold("right")
        self.hold("left")
        self.vr.start()
        offset = np.array((0.04, 0.0, 0.02))  # in the station (left base) frame
        self.hold("right", offset)
        self.settle("right", right + self.RIGHT_FROM_LEFT[:3, :3] @ offset)
        self.hold("left", offset)
        self.settle("left", left + offset)

    def test_the_trigger_sets_the_gripper_while_the_grip_is_held(self):
        from raiden.control.vr.teleop import _VR_GRIPPER_SPEED

        follower = self.backend.followers["left"]
        self.hold("left", grip=False, trigger=1.0)
        self.vr.start()
        self.stays("left")  # released: the trigger does nothing
        self.hold("left", trigger=1.0)  # gripped
        self.gripper("left", 0.0)  # closed
        self.hold("left", trigger=0.25)  # a quarter pulled
        self.gripper("left", 0.75)
        self.hold("left", grip=False)  # let go of both: the gripper stays
        self.stays("left")
        steps = np.abs(np.diff([c[6] for c in follower.commands]))
        self.assertLessEqual(steps.max(), _VR_GRIPPER_SPEED * 0.01 + 1e-9)

    def test_a_lost_controller_holds_the_arm_and_the_gripper(self):
        start = self.grasp("left")[:3, 3]
        self.hold("left", trigger=0.5)
        self.vr.start()
        self.gripper("left", 0.5)
        self.hold("left", (0.0, 0.03, 0.0), trigger=0.5)
        self.settle("left", start + (0.0, 0.03, 0.0))
        self.source.drop("left")  # disconnected
        self.stays("left")
        # Tracking lost with the grip and trigger held: both hold.
        self.source.set("left", pose=None, grip=True, trigger=1.0)
        self.stays("left")

    def test_a_blocked_arm_does_not_wind_up_the_command(self):
        from raiden.control.vr.teleop import _VR_MAX_JOINT_LEAD

        follower = self.backend.followers["left"]
        self.hold("left")
        self.vr.start()
        # Wait for the loop to be running, not a fixed time: its first iteration
        # can take most of a second on a CPU-only machine (the first IK call
        # compiles), and a hand that moves during that stall arrives as one 30 cm
        # jump, which the loop rightly treats as a tracking snap and re-anchors.
        deadline = time.monotonic() + 10.0
        while len(follower.commands) < 5 and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertGreaterEqual(len(follower.commands), 5, "VR loop never started")
        follower.blocked = True  # e.g. pressed against the table
        stuck, first = follower.get_joint_pos(), len(follower.commands)
        for step in range(1, 7):  # 30 cm down, as a hand moves (not a snap)
            self.hold("left", (0.0, 0.0, -0.05 * step))
            time.sleep(0.05)
        time.sleep(1.2)
        lead = np.abs(np.array(follower.commands[first:])[:, :6] - stuck[:6]).max()
        self.assertGreater(lead, _VR_MAX_JOINT_LEAD / 2)  # it did push
        one_step = 2.0 * 0.01  # jparse_step's max_joint_velocity × dt
        self.assertLessEqual(lead, _VR_MAX_JOINT_LEAD + one_step + 1e-9)

    def test_a_soft_pause_holds_the_arms_then_ends_the_session(self):
        follower = self.backend.followers["left"]
        self.hold("left")
        self.vr.start()
        self.controller.enable_estop()
        self.addCleanup(self.controller.disable_estop)
        time.sleep(0.2)
        held = follower.get_joint_pos()
        self.controller.soft_pause(duration=0.5)
        self.hold("left", (0.0, 0.05, 0.0))
        time.sleep(0.3)
        np.testing.assert_allclose(follower.get_joint_pos(), held, atol=1e-5)
        for thread in self.vr._vr_threads:
            thread.join(timeout=3.0)
            self.assertFalse(thread.is_alive())
        self.assertTrue(self.controller.session_estop_requested)
        np.testing.assert_allclose(follower.get_joint_pos(), held, atol=1e-5)

    def test_bimanual_vr_needs_the_bimanual_transform(self):
        from raiden.control.vr.teleop import VRTeleop
        from raiden.robot.controller import RobotController

        missing = str(self.calibration.with_name("missing.json"))
        with mock.patch("raiden._config.CALIBRATION_FILE", missing):
            with self.assertRaisesRegex(RuntimeError, "bimanual transform"):
                self.vr.attach(self.source)
            single = RobotController(
                use_right_leader=False, use_left_leader=False, use_right_follower=False
            )
            single.initialize_robots()
            VRTeleop(single).attach(self.source)  # left arm only
        self.calibration.write_text(json.dumps({"cameras": {}}))
        with self.assertRaisesRegex(RuntimeError, "bimanual transform"):
            self.vr.attach(self.source)

    def test_a_tracking_snap_re_anchors_instead_of_moving_the_arm(self):
        start = self.grasp("left")[:3, 3]
        self.hold("left")
        self.vr.start()
        self.hold("left", (0.0, 0.03, 0.0))
        self.settle("left", start + (0.0, 0.03, 0.0))
        self.hold("left", (0.0, 0.33, 0.0))  # tracking lost, then found 30 cm off
        self.stays("left")
        self.hold("left", (0.0, 0.33, -0.03))  # following again, from there
        self.settle("left", start + (0.0, 0.03, -0.03))

    def test_an_emergency_stop_closes_the_source_before_the_process_exits(self):
        # Ctrl-C ends the process inside emergency_stop(), so the interface never
        # gets to close the source (for the Quest: the headset's sleep).
        import itertools

        self.vr.start()
        clock = itertools.count(step=10)  # time.time(): no 5 s hold to wait out
        with (
            mock.patch("raiden.robot.controller.time.time", lambda: next(clock)),
            mock.patch.object(self.controller, "move_to_home_positions"),
            mock.patch("raiden.robot.controller.os._exit", side_effect=SystemExit),
        ):
            with self.assertRaises(SystemExit):
                self.controller.emergency_stop()
        self.assertTrue(self.source.closed)

    def test_vr_teleop_needs_a_source_and_a_positive_scale(self):
        from raiden.control.vr.teleop import VRTeleop
        from raiden.robot.controller import RobotController

        with self.assertRaisesRegex(RuntimeError, "attach"):
            VRTeleop(RobotController()).start()
        with self.assertRaises(ValueError):
            self.vr.start(scale=0.0)


if __name__ == "__main__":
    unittest.main()
