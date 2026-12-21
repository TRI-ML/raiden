"""The LeRobot repo on the reading side: the reader, rd visualize (a Rerun recording) and the IK
keyframes of rd replay --source lerobot."""

from __future__ import annotations

import numpy as np
import pytest
from tests.dataset.conftest import CAMS, fk, make_recording

from raiden.dataset.reader import Repo


def test_reader_episode_access(repo_v3, repo_v21):
    for out, _ in (repo_v3, repo_v21):
        repo = Repo(out)
        assert len(repo) == 3 and repo.cameras == [
            "ego_camera",
            "scene_camera",
            "left_wrist_camera",
            "right_wrist_camera",
        ]
        ep = repo.episode(repo.episode_ids[1])
        assert ep.index == 1 and ep.task == "ToastBread"
        assert ep.column("observation.state").shape == (ep.num_frames, 14)
        assert ep.extrinsics("ego_camera").shape == (ep.num_frames, 4, 4)
        img = ep.frame("observation.images.ego_camera", ep.num_frames - 1)
        assert img.shape == (64, 96, 3) and img.dtype == np.uint8
        with pytest.raises(IndexError):
            ep.frame("observation.images.ego_camera", ep.num_frames)
        with pytest.raises(KeyError):
            repo.episode("nope")
        ep.close()


def test_visualize_writes_a_recording(repo_v3, tmp_path):
    pytest.importorskip("rerun")
    from raiden.dataset.viz import visualize_episode

    rrd = tmp_path / "ep.rrd"
    visualize_episode(
        repo_v3[0], episode="2", save=rrd, robot_model=False, right_eye=True
    )
    assert rrd.exists() and rrd.stat().st_size > 10_000


def test_replay_keyframes_are_each_arms_fk(repo_v3, kin):
    """rd replay --source lerobot: the right arm's commanded pose back in its own base equals
    FK(commanded joints), so IK on it reproduces the commands."""
    from raiden.robot.replay import lerobot_ik_keyframes

    ep = Repo(repo_v3[0]).episode(0)
    keys = lerobot_ik_keyframes(ep)
    cmd = ep.column("action")
    assert keys.shape == (ep.num_frames, 26)
    for i in (0, ep.num_frames - 1):
        for off, q in ((0, cmd[i, 0:6]), (13, cmd[i, 7:13])):
            T = fk(kin, q)
            assert np.allclose(keys[i, off : off + 3], T[:3, 3], atol=1e-5)
            assert np.allclose(
                keys[i, off + 3 : off + 12], T[:3, :3].reshape(9), atol=1e-5
            )
    assert np.allclose(keys[:, 12], cmd[:, 6]) and np.allclose(keys[:, 25], cmd[:, 13])


def test_cli_convert_visualize_wiring(tmp_path, monkeypatch, capsys):
    """rd convert / rd visualize through raiden.cli.main (the fake reader patched in)."""
    import sys

    import raiden.cli as cli
    from tests.dataset.conftest import fake_open

    from raiden.dataset import sources as S

    make_recording(tmp_path, "Tea", "0000", "2026-09-01T15:38:27.477654", n=16)
    make_recording(
        tmp_path, "Tea", "0001", "2026-09-01T15:40:00.000000", n=12, status="failure"
    )
    monkeypatch.setattr(S, "open_stream", fake_open)
    out = tmp_path / "lr"
    argv = [
        "rd",
        "convert",
        "--out",
        str(out),
        "--data-dir",
        str(tmp_path),
        "--task",
        "Tea",
        "--format",
        "v2.1",
        "--cameras",
        *CAMS[:2],
    ]
    monkeypatch.setattr(sys, "argv", list(argv))
    cli.main()
    printed = capsys.readouterr().out
    assert "PASS" in printed and "v2.1: 1 episode(s)" in printed
    repo = Repo(out)
    assert repo.version == "v2.1" and len(repo) == 1
    assert repo.video_keys == [
        "observation.images.ego_camera",
        "observation.images.ego_camera_right_eye",
        "observation.images.left_wrist_camera",
        "observation.images.left_wrist_camera_right_eye",
    ]
    # an existing repo is refused
    monkeypatch.setattr(sys, "argv", list(argv))
    with pytest.raises(FileExistsError):
        cli.main()
    pytest.importorskip("rerun")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rd",
            "visualize",
            "--path",
            str(out),
            "--episode",
            "0",
            "--save",
            str(tmp_path / "v.rrd"),
            "--no-robot-model",
        ],
    )
    cli.main()
    assert (tmp_path / "v.rrd").exists()


def test_replay_requires_matching_frame_metadata(repo_v3):
    from raiden.robot.replay import lerobot_ik_keyframes

    ep = Repo(repo_v3[0]).episode(0)
    for record in ({}, {**ep.record, "episode_id": "wrong"}):
        ep.record = record
        with pytest.raises(ValueError, match="frame metadata"):
            lerobot_ik_keyframes(ep)


@pytest.mark.parametrize("arm", ["left", "right"])
def test_replay_reports_missed_ik_and_keeps_going(monkeypatch, capsys, arm):
    from raiden.robot import replay

    monkeypatch.setattr(replay, "_get_kinematics", lambda: object())
    # per keyframe: left, then right; ``arm`` misses keyframe 1 of 3
    calls = iter(
        [(True, np.zeros(6)), (True, np.zeros(6))]
        + [(arm != "left", np.zeros(6)), (arm != "right", np.zeros(6))]
        + [(True, np.zeros(6)), (True, np.zeros(6))]
    )
    monkeypatch.setattr(replay, "_ik_6dof", lambda *_: next(calls))
    monkeypatch.setattr(replay, "_ik_miss", lambda *_: (12.5, 0.3))
    left, right = replay._solve_ik_sequence(
        np.zeros((3, 26)), True, np.zeros(7), np.zeros(7), 150
    )
    assert left is not None and right is not None
    out = capsys.readouterr().out
    assert (
        f"IK: {arm} arm missed 1 of 3 keyframes (median 12.5 mm; worst 12.5 mm, 0.30° "
        "at keyframe 1)" in out
    )
    other = "right" if arm == "left" else "left"
    assert f"IK: {other} arm reached all 3 keyframes" in out


@pytest.mark.parametrize("arm", ["left", "right"])
def test_replay_stops_on_non_finite_ik(monkeypatch, arm):
    from raiden.robot import replay

    monkeypatch.setattr(replay, "_get_kinematics", lambda: object())
    bad = np.full(6, np.nan)
    calls = iter([(True, bad if arm == "left" else np.zeros(6)), (True, bad)])
    monkeypatch.setattr(replay, "_ik_6dof", lambda *_: next(calls))
    with pytest.raises(
        RuntimeError, match=f"keyframe 0: {arm} arm IK returned non-finite"
    ):
        replay._solve_ik_sequence(
            np.zeros((2, 26)), True, np.zeros(7), np.zeros(7), 150
        )


def test_ik_miss_in_millimetres_and_degrees():
    from types import SimpleNamespace

    from scipy.spatial.transform import Rotation

    from raiden.robot import replay

    reached = np.eye(4)
    reached[:3, :3] = Rotation.from_euler("z", 2.0, degrees=True).as_matrix()
    reached[:3, 3] = [0.1, 0.2, 0.303]
    kin = SimpleNamespace(
        _configuration=SimpleNamespace(model=SimpleNamespace(nq=8)),
        fk=lambda q: reached,
    )
    target = np.eye(4)
    target[:3, 3] = [0.1, 0.2, 0.3]
    pos_mm, rot_deg = replay._ik_miss(kin, np.zeros(6), target)
    assert pos_mm == pytest.approx(3.0)
    assert rot_deg == pytest.approx(2.0)


def test_replay_preserves_fractional_rate_duration(monkeypatch):
    from raiden.robot import replay

    monkeypatch.setattr(replay, "_get_kinematics", lambda: object())
    monkeypatch.setattr(replay, "_ik_6dof", lambda kin, pose, q: (True, q))
    actions = np.zeros((31, 26))
    actions[:, 12] = np.linspace(0, 1, len(actions))
    # 30 intervals at 30 fps with stride 4 span 4 seconds, even at 100 Hz.
    left, right = replay._solve_ik_sequence(
        actions, False, np.zeros(7), None, 100, camera_hz=30 / 4
    )
    assert right is None
    np.testing.assert_allclose(left[:, 6], np.linspace(0, 1, 401), atol=1e-6)
