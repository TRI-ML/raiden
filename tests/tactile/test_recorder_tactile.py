"""Tests for the tactile hooks in raiden.recorder, without hardware.

WHY THIS EXISTS: rd record zeroes the tactile sensors at the start press, saves
their takes at the stop press, and writes what happened to metadata.json, which
rd convert reads to put tactile frames on the camera clock. A missing clock
offset, a take started twice, or a crash on a failed start would lose or misalign
tactile data silently. A fake camera and a fake sidecar stand in for hardware.

Run with::

    uv run pytest tests/tactile/test_recorder_tactile.py
"""

from raiden.recorder import DemonstrationRecorder, episode_holds_data
from raiden.tactile.base import TactileError


class FakeCamera:
    name = "scene_camera"

    def get_current_timestamp_ns(self) -> int:
        import time

        return time.time_ns() + 1_000  # camera clock 1 µs ahead of the host


class FakeSidecar:
    kind = "fake"
    sensors = {"left_gripper_left": {"board": "READOUT60", "n_taxels": 250}}

    def __init__(self, fail_start: bool = False):
        self.fail_start = fail_start
        self.started = 0
        self.stopped = 0

    def start_episode(self, episode_dir):
        self.started += 1
        if self.fail_start:
            raise TactileError("board unplugged")
        return {
            "ok": True,
            "t_start": 1.0,
            "baseline": {"left_gripper_left": {}},
            "baselines": {"left_gripper_left": [100.0] * 250},
        }

    def stop_episode(self):
        self.stopped += 1
        return {
            "ok": True,
            "t_stop": 2.0,
            "sensors": {"left_gripper_left": {"frames": 400, "hz": 200.0}},
        }


class FakeViewer:
    def __init__(self, broken: bool = False):
        self.broken = broken
        self.calls = []

    def episode_started(self, label, baselines):
        self.calls.append(("started", label, baselines))
        if self.broken:
            raise RuntimeError("window closed")

    def episode_stopped(self):
        self.calls.append(("stopped",))
        if self.broken:
            raise RuntimeError("window closed")


def make_recorder(tmp_path, sidecar, viewer=None):
    return DemonstrationRecorder(
        cameras=[FakeCamera()],
        robot_controller=None,
        recording_dir=tmp_path / "0000",
        task_name="t",
        task_instruction="i",
        interface=None,
        tactile=sidecar,
        tactile_viewer=viewer,
    )


def test_start_runs_once_per_episode_and_records_the_offset(tmp_path):
    sidecar = FakeSidecar()
    rec = make_recorder(tmp_path, sidecar)
    rec.start_tactile()
    rec.start_tactile()  # start_recording() calls it again; must be a no-op
    assert sidecar.started == 1
    meta = rec._tactile_meta
    assert meta["type"] == "fake"  # rd convert picks the loader by type
    assert meta["sensors"] == FakeSidecar.sensors
    assert 0 < meta["clock_offset_ns_start"] < 1_000_000  # ~1 µs, not host time
    assert meta["t_start_host"] == 1.0


def test_stop_saves_the_takes_and_a_second_offset(tmp_path):
    sidecar = FakeSidecar()
    rec = make_recorder(tmp_path, sidecar)
    rec.start_tactile()
    rec._stop_tactile()
    meta = rec._tactile_meta
    assert sidecar.stopped == 1
    assert meta["takes"]["left_gripper_left"]["frames"] == 400
    assert "clock_offset_ns_stop" in meta and "error" not in meta


def test_failed_start_is_recorded_and_stop_is_skipped(tmp_path):
    sidecar = FakeSidecar(fail_start=True)
    rec = make_recorder(tmp_path, sidecar)
    rec.start_tactile()  # must not raise: the episode records without tactile
    assert rec._tactile_meta == {"error": "board unplugged"}
    rec._stop_tactile()
    assert sidecar.stopped == 0


def test_no_sidecar_means_no_tactile_metadata(tmp_path):
    rec = make_recorder(tmp_path, None)
    rec.start_tactile()
    rec._stop_tactile()
    assert rec._tactile_meta is None


def test_an_episode_with_only_tactile_data_holds_data(tmp_path):
    episode = tmp_path / "0000"
    take = episode / "tactile" / "left_gripper_left" / "tactile.npz"
    take.parent.mkdir(parents=True)
    assert not episode_holds_data(episode)
    take.write_bytes(b"npz")
    assert episode_holds_data(episode)


def test_preview_follows_the_episode_with_its_baseline(tmp_path):
    viewer = FakeViewer()
    rec = make_recorder(tmp_path, FakeSidecar(), viewer)
    rec.start_tactile()
    rec._stop_tactile()
    started, stopped = viewer.calls
    assert started[:2] == ("started", "0000")
    assert started[2]["left_gripper_left"][0] == 100.0  # the episode's zero
    assert stopped == ("stopped",)


def test_a_broken_preview_never_disturbs_recording(tmp_path):
    sidecar = FakeSidecar()
    rec = make_recorder(tmp_path, sidecar, FakeViewer(broken=True))
    rec.start_tactile()
    rec._stop_tactile()
    assert sidecar.started == 1 and sidecar.stopped == 1
    assert "error" not in rec._tactile_meta
