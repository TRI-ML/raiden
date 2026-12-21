"""The quest VR source: a Meta Quest's controllers over adb, in the station frame
from a headset facing the operator. Offline: a stand-in for oculus_reader's stream."""

import contextlib
import importlib.util
import io
import sys
import threading
import time
import types
import unittest
from unittest import mock

import numpy as np
from scipy.spatial.transform import Rotation

HAS_STATION_STACK = all(
    importlib.util.find_spec(name) for name in ("i2rt", "jax", "pyroki", "cv2")
)

#: Where the operator's right and left hands start (station frame).
RIGHT, LEFT = np.array([0.4, -0.3, 0.2]), np.array([0.4, 0.3, 0.2])


def pose(position, rotvec=(0.0, 0.0, 0.0)) -> np.ndarray:
    """A hand pose in the station frame."""
    T = np.eye(4)
    T[:3, :3] = Rotation.from_rotvec(rotvec).as_matrix()
    T[:3, 3] = position
    return T


class FakeDevice:
    """pure-python-adb's device: the shell commands it was sent."""

    def __init__(self):
        self.commands = []
        self.fails = False

    def shell(self, command, handler=None):
        if self.fails:
            raise RuntimeError("device offline")
        self.commands.append(command)
        if handler is not None:
            handler(None)  # the stream's connection


class FakeReader:
    """oculus_reader's OculusReader: the latest sample, replaced with each frame."""

    def __init__(self):
        self._lock = threading.Lock()
        self.last = ({}, {})
        self.running = True
        self.thread = None
        self.device = FakeDevice()

    def get_transformations_and_buttons(self):
        with self._lock:
            return self.last

    def read_logcat_by_line(self, connection):
        pass  # the stream: tests send() samples instead

    def send(self, right=None, left=None, **buttons):
        """Both hands' station-frame poses (None: not tracked), and their buttons."""
        from raiden.control.vr.quest import FACING_OPERATOR

        headset_from_station = np.eye(4)
        headset_from_station[:3, :3] = FACING_OPERATOR.T
        transforms, sent = {}, {}
        for key, hand, names in (
            ("r", right, ("A", "B", "RThU", "RJ", "RG", "RTr")),
            ("l", left, ("X", "Y", "LThU", "LJ", "LG", "LTr")),
        ):
            if hand is None:
                continue
            transforms[key] = headset_from_station @ hand  # the headset's own frame
            sent.update({name: bool(buttons.get(name, False)) for name in names})
            trigger = "rightTrig" if key == "r" else "leftTrig"
            sent[trigger] = (float(buttons.get(trigger, 0.0)),)
        with self._lock:
            self.last = (transforms, sent)


@unittest.skipUnless(HAS_STATION_STACK, "Install the station dependencies")
class QuestSourceTest(unittest.TestCase):
    def setUp(self):
        from raiden.control.vr.quest import QuestSource

        self.reader = FakeReader()
        self.source = QuestSource(reader=self.reader)
        settle = mock.patch("raiden.control.vr.quest.SETTLE_S", 0.0)  # news at once
        settle.start()
        self.addCleanup(settle.stop)

    def send(self, right=RIGHT, left=LEFT, **buttons):
        self.reader.send(
            pose(right) if right is not None else None,
            pose(left) if left is not None else None,
            **buttons,
        )

    def test_the_headset_faces_the_operator(self):
        from raiden.control.vr.quest import FACING_OPERATOR

        # Away from the headset, to its right and up: forward, left and up.
        np.testing.assert_array_equal(FACING_OPERATOR @ [0, 0, 1], [1, 0, 0])
        np.testing.assert_array_equal(FACING_OPERATOR @ [1, 0, 0], [0, 1, 0])
        np.testing.assert_array_equal(FACING_OPERATOR @ [0, 1, 0], [0, 0, 1])

        self.send()
        before = self.source.read("right").pose
        turn = (0.0, 0.0, np.radians(30))
        self.reader.send(pose(RIGHT + [0.05, -0.1, 0.02], turn), pose(LEFT))
        after = self.source.read("right").pose
        # The hand's motion, in station axes, with no calibration.
        np.testing.assert_allclose(after[:3, 3] - before[:3, 3], [0.05, -0.1, 0.02])
        np.testing.assert_allclose(
            after[:3, :3] @ before[:3, :3].T,
            Rotation.from_rotvec(turn).as_matrix(),
            atol=1e-9,
        )

    def test_grip_trigger_and_face_buttons_are_the_quest_ones(self):
        self.send(RG=True, rightTrig=0.6, A=True, LG=False, leftTrig=1.2, Y=True)
        right, left = self.source.read("right"), self.source.read("left")
        self.assertEqual(
            (right.grip, right.trigger, right.primary, right.secondary),
            (True, 0.6, True, False),
        )
        self.assertEqual(
            (left.grip, left.trigger, left.primary, left.secondary),
            (False, 1.0, False, True),
        )

    def test_a_stopped_stream_or_a_missing_controller_reads_nothing(self):
        self.send(left=None)
        self.assertIsNotNone(self.source.read("right"))
        self.assertIsNone(self.source.read("left"))  # off, or out of view
        time.sleep(0.3)  # no new frame: the headset slept or the cable came out
        self.assertIsNone(self.source.read("right"))

    def test_it_says_once_when_the_stream_stops_and_when_it_comes_back(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.source.read("right")  # nothing has arrived yet: no news
            self.send()
            self.source.read("right")
            time.sleep(0.3)
            self.source.read("right")
            self.source.read("left")
            self.send()
            self.source.read("right")
        lines = out.getvalue().splitlines()
        self.assertEqual(len(lines), 2, lines)
        self.assertIn("the arms hold", lines[0])
        self.assertIn("controllers tracked", lines[1])

    def test_a_flicker_holds_the_arms_but_is_not_news(self):
        out = io.StringIO()
        with (
            contextlib.redirect_stdout(out),
            mock.patch("raiden.control.vr.quest.SETTLE_S", 0.3),
        ):
            for _ in range(3):  # tracking comes and goes, never for long
                self.send(right=RIGHT, left=RIGHT, RG=True)
                self.assertIsNone(self.source.read("right").pose)  # holds at once
                time.sleep(0.1)
                self.send(RG=True)
                self.assertIsNotNone(self.source.read("right").pose)
                time.sleep(0.1)
            self.send(right=RIGHT, left=RIGHT, RG=True)
            self.source.read("right")
            time.sleep(0.35)
            self.send(right=RIGHT, left=RIGHT, RG=True)
            self.source.read("right")  # untracked for long enough: news
        lines = out.getvalue().splitlines()
        self.assertEqual(len(lines), 1, lines)
        self.assertIn("not tracked", lines[0])

    def test_untracked_controllers_hold_the_arms_but_keep_their_buttons(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.send(right=RIGHT, left=RIGHT, RG=True, A=True)  # one pose for both
            right = self.source.read("right")
            self.source.read("left")
            self.send(right=RIGHT, left=RIGHT + 1e-4, RG=True)  # as the Quest jitters
            self.source.read("right")
            self.send(RG=True)
            tracked = self.source.read("right")
        self.assertIsNone(right.pose)  # the arm holds
        self.assertTrue(right.grip and right.primary)  # A still stops a take
        self.assertIsNotNone(tracked.pose)
        lines = out.getvalue().splitlines()
        self.assertEqual(len(lines), 2, lines)
        self.assertIn("not tracked", lines[0])
        self.assertIn("controllers tracked", lines[1])

    def test_it_says_when_nothing_arrives_after_opening(self):
        from raiden.control.vr import quest

        out = io.StringIO()
        with (
            contextlib.redirect_stdout(out),
            mock.patch.object(quest, "STARTUP_S", 0.1),
        ):
            self.assertIsNone(self.source.read("right"))  # still starting: quiet
            time.sleep(0.15)
            self.assertIsNone(self.source.read("right"))
            self.source.read("left")
        lines = out.getvalue().splitlines()
        self.assertEqual(len(lines), 1, lines)
        self.assertIn("nothing from the headset yet", lines[0])

    def test_opening_wakes_the_headset_and_keeps_it_awake_until_closed(self):
        from raiden.control.vr.quest import _KEEP_AWAKE, _RESTORE_SLEEP, _WAKE

        self.assertEqual(self.reader.device.commands, [_WAKE, _KEEP_AWAKE])
        self.source.close()
        self.source.close()  # the interface, the e-stop or the exit: once is enough
        self.assertEqual(
            self.reader.device.commands, [_WAKE, _KEEP_AWAKE, _RESTORE_SLEEP]
        )

    def test_an_exit_that_skips_close_still_lets_the_headset_sleep(self):
        from raiden.control.vr import quest

        with mock.patch.object(quest.atexit, "register") as register:
            source = quest.QuestSource(reader=self.reader)
        register.assert_called_once_with(source.close)
        with mock.patch.object(quest.atexit, "unregister") as unregister:
            source.close()
        unregister.assert_called_once_with(source.close)

    def test_the_headset_wakes_before_its_app_starts_streaming(self):
        from raiden.control.vr.quest import _KEEP_AWAKE, _START_APP, _WAKE, QuestSource

        reader = FakeReader()

        def oculus_reader(run=True):
            self.assertFalse(run)  # not its own thread: that one is not a daemon
            return reader

        package = types.ModuleType("oculus_reader")
        package.reader = types.ModuleType("oculus_reader.reader")
        package.reader.OculusReader = oculus_reader
        modules = {"oculus_reader": package, "oculus_reader.reader": package.reader}
        with mock.patch.dict(sys.modules, modules):
            source = QuestSource()
        self.addCleanup(source.close)
        reader.thread.join(timeout=1.0)
        self.assertTrue(reader.running)
        self.assertTrue(reader.thread.daemon)  # never holds up an exit
        self.assertEqual(
            reader.device.commands, [_WAKE, _KEEP_AWAKE, _START_APP, "logcat -T 0"]
        )

    def test_an_unreachable_headset_only_warns_about_its_sleep(self):
        from raiden.control.vr.quest import QuestSource

        self.reader.device.fails = True
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            source = QuestSource(reader=self.reader)
            source.close()
        self.assertIn("could not keep the headset awake", out.getvalue())
        self.assertIn("automation_disable", out.getvalue())

    def test_closing_stops_the_stream(self):
        self.reader.thread = threading.Thread(target=lambda: None)
        self.reader.thread.start()
        self.source.close()
        self.assertFalse(self.reader.running)
        self.assertFalse(self.reader.thread.is_alive())

    def test_without_oculus_reader_or_a_headset_it_explains(self):
        from raiden.control.vr.quest import QuestSource
        from raiden.control.vr.source import VRSourceUnavailable

        with mock.patch.dict(sys.modules, {"oculus_reader.reader": None}):
            with self.assertRaisesRegex(VRSourceUnavailable, r"raiden\[quest\]"):
                QuestSource()

        def unreachable(**kwargs):
            sys.exit(1)  # as oculus_reader does without a headset

        package = types.ModuleType("oculus_reader")
        package.reader = types.ModuleType("oculus_reader.reader")
        package.reader.OculusReader = unreachable
        modules = {"oculus_reader": package, "oculus_reader.reader": package.reader}
        with mock.patch.dict(sys.modules, modules):
            with self.assertRaisesRegex(VRSourceUnavailable, "adb devices"):
                QuestSource()

    def test_raiden_builds_it_in(self):
        from raiden.control.vr.quest import QuestSource
        from raiden.control.vr.source import available_sources, open_vr_source

        self.assertNotIn("quest", available_sources())  # no plugin of its own
        with mock.patch("raiden.control.vr.quest._connect", return_value=FakeReader()):
            source = open_vr_source("quest")
        self.addCleanup(source.close)
        self.assertIsInstance(source, QuestSource)


if __name__ == "__main__":
    unittest.main()
