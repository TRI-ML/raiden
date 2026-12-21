"""The hardware backend seam: option parsing, selection, and the station hooks."""

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from raiden.hardware import (
    BackendUnavailable,
    HardwareBackend,
    StationBackend,
    load_backend,
)
from raiden.hardware import registry
from raiden.hardware.options import split_backend_args

HAS_STATION_STACK = all(
    importlib.util.find_spec(name) for name in ("i2rt", "jax", "pyroki", "cv2")
)


class SplitArgsTest(unittest.TestCase):
    def test_switch_and_options_anywhere_on_the_line(self):
        name, options, rest = split_backend_args(
            [
                "teleop",
                "--sim",
                "--control",
                "spacemouse",
                "--sim-task",
                "hang_mugs",
                "--sim-viewer-port=8090",
                "--sim-headless",
                "--arms",
                "bimanual",
            ]
        )
        self.assertEqual(name, "sim")
        self.assertEqual(
            options, {"task": "hang_mugs", "viewer_port": "8090", "headless": "true"}
        )
        self.assertEqual(
            rest, ["teleop", "--control", "spacemouse", "--arms", "bimanual"]
        )

    def test_no_switch_leaves_the_line_alone(self):
        argv = ["record", "--control", "leader"]
        self.assertEqual(split_backend_args(argv), (None, {}, argv))

    def test_options_without_the_switch_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "require --sim"):
            split_backend_args(["teleop", "--sim-task", "hang_mugs"])

    def test_double_dash_stops_parsing(self):
        _, _, rest = split_backend_args(["serve", "--sim", "--", "--sim-task"])
        self.assertEqual(rest, ["serve", "--", "--sim-task"])


class RecordingBackend(HardwareBackend):
    name = "fake"
    capabilities = frozenset()
    data_namespace = "fake"

    def __init__(self, config_dir=None):
        self._config_dir = config_dir
        self.arms, self.cameras = [], []

    def config_dir(self):
        return self._config_dir

    def station_name(self):
        return "fake-station"

    def missing_can_interfaces(self, interfaces):
        return [name for name in interfaces if "leader" in name]

    def make_arm(self, *, role, side, channel, gripper_type):
        arm = FakeArm()
        self.arms.append((role, side, channel, arm))
        return arm

    def make_camera(self, *, name, camera_type, serial, fps):
        self.cameras.append((name, camera_type, serial, fps))
        return mock.MagicMock(name=name)

    def provenance(self):
        return {"backend": "fake", "version": "1"}


class FakeArm:
    def __init__(self):
        self.gains = []

    def update_kp_kd(self, kp, kd):
        self.gains.append((np.asarray(kp), np.asarray(kd)))

    def get_joint_pos(self):
        return np.zeros(7)

    def close(self):
        pass


class RegistryTest(unittest.TestCase):
    def tearDown(self):
        registry._active = None

    def test_station_is_the_default_and_unknown_backends_explain_themselves(self):
        self.assertIsInstance(registry.active(), StationBackend)
        with mock.patch.object(registry, "available_backends", return_value={}):
            with self.assertRaisesRegex(BackendUnavailable, "pip install raiden-sim"):
                load_backend("sim", {"task": "hang_mugs"})

    def test_factories_receive_their_options(self):
        received = {}

        def factory(options):
            received.update(options)
            return RecordingBackend()

        entry = mock.MagicMock()
        entry.load.return_value = factory
        with mock.patch.object(
            registry, "available_backends", return_value={"fake": entry}
        ):
            backend = load_backend("fake", {"task": "x"})
        self.assertIsInstance(backend, RecordingBackend)
        self.assertEqual(received, {"task": "x"})

    def test_activation_redirects_config_before_station_modules_load(self):
        # A fresh interpreter: raiden._config must see the backend's directory.
        with tempfile.TemporaryDirectory() as directory:
            code = f"""
import os, sys
sys.path.insert(0, {str(Path(__file__).resolve().parents[1])!r})
from raiden.hardware import HardwareBackend, activate
class B(HardwareBackend):
    name = "fake"; data_namespace = "fake"
    def config_dir(self): return __import__("pathlib").Path({directory!r})
    def station_name(self): return "fake-station"
activate(B())
from raiden import _config
print(_config.CAMERA_CONFIG); print(_config.station_name()); print(_config.S3_RAW_STAGE)
"""
            out = subprocess.run(
                [sys.executable, "-c", code], capture_output=True, text=True, check=True
            ).stdout.split()
            self.assertEqual(
                out, [f"{directory}/camera.json", "fake-station", "fake/raw"]
            )

    def test_activation_after_config_import_is_refused(self):
        import raiden._config  # noqa: F401

        with tempfile.TemporaryDirectory() as directory, mock.patch.dict(os.environ):
            os.environ.pop("RAIDEN_CONFIG_DIR", None)
            with self.assertRaisesRegex(RuntimeError, "before importing"):
                registry.activate(RecordingBackend(Path(directory)))


@unittest.skipUnless(HAS_STATION_STACK, "Install the station dependencies")
class StationHooksTest(unittest.TestCase):
    def setUp(self):
        self.backend = RecordingBackend()
        registry._active = self.backend

    def tearDown(self):
        registry._active = None

    def test_controller_builds_every_arm_through_the_backend(self):
        from raiden.robot.controller import FOLLOWER_KD, FOLLOWER_KP, RobotController

        controller = RobotController(use_right_leader=False, use_left_leader=False)
        controller.check_can_interfaces()
        controller.initialize_robots()
        built = sorted(
            (role, side, channel) for role, side, channel, _ in self.backend.arms
        )
        self.assertEqual(
            built,
            [
                ("follower", "left", "can_follower_l"),
                ("follower", "right", "can_follower_r"),
            ],
        )
        for _, _, _, arm in self.backend.arms:
            np.testing.assert_array_equal(arm.gains[-1][0], FOLLOWER_KP)
            np.testing.assert_array_equal(arm.gains[-1][1], FOLLOWER_KD)
        with self.assertRaisesRegex(RuntimeError, "can_leader_l"):
            RobotController().check_can_interfaces()

    def test_camera_config_creates_cameras_through_the_backend(self):
        from raiden.camera_config import CameraConfig

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "camera.json"
            path.write_text(
                json.dumps(
                    {
                        "scene_camera": {
                            "serial": "sim-0",
                            "type": "sim",
                            "role": "scene",
                            "fps": 15,
                        }
                    }
                )
            )
            CameraConfig(str(path)).create_camera("scene_camera")
        self.assertEqual(self.backend.cameras, [("scene_camera", "sim", "sim-0", 15)])

    def test_converter_reads_plugin_playback_cameras(self):
        from raiden.cameras.base import CameraFrame
        from raiden.dataset.sources import PlaybackStream

        class Playback:
            def __init__(self):
                self.index = -1
                self.closed = False

            def grab(self):
                self.index += 1
                return self.index < 3

            def get_frame(self):
                color = np.full((4, 6, 3), self.index, np.uint8)
                return CameraFrame(
                    color, np.full((4, 6), 0.5, np.float32), 1000 + self.index
                )

            def get_camera_info(self):
                return {
                    "fx": 5.0,
                    "fy": 5.0,
                    "cx": 3.0,
                    "cy": 2.0,
                    "width": 6,
                    "height": 4,
                }

            def close(self):
                self.closed = True

        cam = Playback()
        stream = PlaybackStream(cam, Path("x.simcam"), "scene_camera", "simcam")
        frames = list(stream)
        self.assertEqual([f.timestamp_ns for f in frames], [1000, 1001, 1002])
        self.assertEqual(stream.intrinsics()["fx"], 5.0)
        self.assertFalse(stream.stereo)
        self.assertIsNone(frames[0].right_bgr)
        np.testing.assert_array_equal(frames[2].left_bgr, np.full((4, 6, 3), 2))
        stream.close()
        self.assertTrue(cam.closed)


if __name__ == "__main__":
    unittest.main()
