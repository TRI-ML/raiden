"""rd serve --record-dir: the real capture and proprio loops over a fake ZED SDK (no hardware)."""

import importlib.util
import json
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

HAS_SERVER_STACK = all(importlib.util.find_spec(m) for m in ("chiral", "cv2"))
CAMERAS = ("ego_camera", "scene_camera", "left_wrist_camera", "right_wrist_camera")
KEYS = {
    "timestamps": (),
    "follower_l_joint_pos_7d": (7,),
    "follower_r_joint_pos_7d": (7,),
    "follower_l_joint_cmd": (7,),
    "follower_r_joint_cmd": (7,),
    "follower_l_joint_pos": (6,),
    "follower_r_joint_pos": (6,),
    "follower_l_gripper_pos": (1,),
    "follower_r_gripper_pos": (1,),
    "control_source": (),
}


class _Params:
    compression_mode = None
    video_filename = ""


class _FakeZed:
    """sl.Camera stand-in: says which thread toggled recording and whether a grab was in flight."""

    def __init__(self):
        self.in_grab = False
        self.toggles = []  # (what, thread name, overlapped a grab)
        self.path = None

    def grab(self, _runtime):
        self.in_grab = True
        time.sleep(0.003)
        self.in_grab = False
        return 0

    def retrieve_image(self, *_):
        pass

    def enable_recording(self, params):
        self.toggles.append(("start", threading.current_thread().name, self.in_grab))
        self.path = Path(params.video_filename)
        self.path.write_bytes(b"svo2")
        return 0

    def disable_recording(self):
        self.toggles.append(("stop", threading.current_thread().name, self.in_grab))


def _fake_sl():
    sl = mock.MagicMock()
    sl.ERROR_CODE.SUCCESS = 0
    sl.RecordingParameters = _Params
    return sl


@unittest.skipUnless(HAS_SERVER_STACK, "needs chiral + cv2 (the station stack)")
class ServeRecordTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # imported here, outside the sys.modules patches below (cv2 does not survive a re-import)
        from raiden.server import RaidenPolicyServer

        cls.Server = RaidenPolicyServer

    def _server(self, record_dir):
        s = self.Server.__new__(self.Server)
        s._record_dir = Path(record_dir) if record_dir else None
        s._record_compression = "h264"
        s._rec_lock = threading.Lock()
        s._rec_state = "off"
        s._rec_rows = []
        s._rec_cam_start_ns = {}
        s._running = True
        s._estop_active = threading.Event()
        s._grab_paused = threading.Event()
        s._last_joint_cmd = None
        s._stereo_method, s._ffs_predictor, s._no_depth, s._resize = (
            "zed",
            None,
            True,
            None,
        )
        s._cam_ts_locks = {n: threading.Lock() for n in CAMERAS}
        s._cam_capture_ts_ns = {}
        s._proprio_history = {}
        s._proprio_stop = threading.Event()
        s.update_image = lambda *a: None
        s.update_proprio = lambda *a: None
        s._get_zed_current_time_ns = time.time_ns
        image = mock.MagicMock()
        image.get_data.return_value = np.zeros((4, 4, 4), dtype=np.uint8)
        s._cam_handles = {
            n: {
                "type": "zed",
                "camera": _FakeZed(),
                "image_mat": image,
                "depth_mat": None,
                "right_mat": None,
                "get_image_ts_ns": time.time_ns,
            }
            for n in CAMERAS
        }
        s._robot = mock.MagicMock()
        s._robot.get_all_observations.side_effect = lambda: {
            arm: {
                "joint_pos": np.full(6, v, dtype=np.float32),
                "gripper_pos": np.float32(1.0),
            }
            for arm, v in (("follower_l", 0.1), ("follower_r", 0.2))
        }
        return s

    def _run(self, s):
        for n, h in s._cam_handles.items():
            threading.Thread(
                target=s._zed_capture_loop,
                args=(n, h, False),
                name=f"cap-{n}",
                daemon=True,
            ).start()
        threading.Thread(target=s._proprio_loop, daemon=True).start()

    def test_records_the_rd_record_layout(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.dict(
                sys.modules, {"pyzed": mock.MagicMock(), "pyzed.sl": _fake_sl()}
            ),
        ):
            sys.modules["pyzed"].sl = sys.modules["pyzed.sl"]
            out = Path(tmp) / "rollout_0000"
            s = self._server(out)
            self._run(s)
            time.sleep(0.1)
            self.assertFalse(out.exists(), "nothing is written before the first reset")
            s._start_recording()
            s._start_recording()  # a second reset does not restart it
            time.sleep(0.25)
            s._last_joint_cmd = np.arange(14, dtype=np.float32)
            time.sleep(0.25)
            s._estop_active.set()  # client gone: the robot log ends here
            time.sleep(0.05)
            n_at_stop = len(s._rec_rows)
            time.sleep(0.2)  # the hold + homing that follows
            self.assertEqual(len(s._rec_rows), n_at_stop)
            s._finish_recording()
            s._finish_recording()  # idempotent
            s._running = False

            self.assertEqual(
                sorted(p.name for p in (out / "cameras").iterdir()),
                sorted(f"{n}.svo2" for n in CAMERAS),
            )
            for n, h in s._cam_handles.items():
                # toggled once each, on that camera's own capture thread, never during a grab
                self.assertEqual(
                    h["camera"].toggles,
                    [("start", f"cap-{n}", False), ("stop", f"cap-{n}", False)],
                )
            d = np.load(out / "robot_data.npz")
            self.assertEqual(set(d.files), set(KEYS))
            n = len(d["timestamps"])
            self.assertEqual(n, n_at_stop)
            self.assertGreater(n, 30)  # ~100 Hz for ~0.55 s
            for k, tail in KEYS.items():
                self.assertEqual(d[k].shape, (n, *tail), k)
            self.assertTrue(np.all(np.diff(d["timestamps"]) > 0))
            # before the first action the command is the measured pose; afterwards the commanded target
            np.testing.assert_allclose(
                d["follower_l_joint_cmd"][0], d["follower_l_joint_pos_7d"][0]
            )
            np.testing.assert_allclose(d["follower_r_joint_cmd"][-1], np.arange(7, 14))
            info = json.loads((out / "recording.json").read_text())
            self.assertEqual(info["cameras"], sorted(CAMERAS))
            self.assertEqual(set(info["camera_start_times_ns"]), set(CAMERAS))
            self.assertEqual(info["rotate180"], ["right_wrist_camera"])
            self.assertEqual(info["robot_frames"], n)
            self.assertAlmostEqual(
                info["duration_s"], (d["timestamps"][-1] - d["timestamps"][0]) / 1e9
            )

    def test_close_path_finalizes_after_the_capture_loops_ended(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.dict(
                sys.modules, {"pyzed": mock.MagicMock(), "pyzed.sl": _fake_sl()}
            ),
        ):
            sys.modules["pyzed"].sl = sys.modules["pyzed.sl"]
            s = self._server(Path(tmp) / "r")
            self._run(s)
            s._start_recording()
            time.sleep(0.2)
            s._running = False  # close(): loops end before the robot has homed
            time.sleep(0.1)
            t0 = time.monotonic()
            s._finish_recording()
            self.assertLess(
                time.monotonic() - t0,
                2.0,
                "must not wait for capture threads that are gone",
            )
            for h in s._cam_handles.values():
                self.assertEqual([t[0] for t in h["camera"].toggles], ["start", "stop"])
            self.assertTrue((Path(tmp) / "r" / "robot_data.npz").is_file())

    def test_off_without_record_dir(self):
        s = self._server("")
        s._start_recording()
        s._finish_recording()
        self.assertEqual(s._rec_state, "off")
        self.assertTrue(all("rec_request" not in h for h in s._cam_handles.values()))

    def test_proprio_loop_stops_before_the_arms_close(self):
        # The recording is finalized after the arms close; the loop must not read them then.
        s = self._server("")
        t = threading.Thread(target=s._proprio_loop, daemon=True)
        t.start()
        time.sleep(0.05)
        self.assertTrue(t.is_alive())
        s._proprio_stop.set()
        t.join(timeout=1.0)
        self.assertFalse(t.is_alive())
        reads = s._robot.get_all_observations.call_count
        time.sleep(0.05)
        self.assertEqual(s._robot.get_all_observations.call_count, reads)


if __name__ == "__main__":
    unittest.main()
