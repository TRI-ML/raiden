"""rd convert on synthetic recordings: raw -> LeRobot v3.0 and v2.1 with Raiden's extras."""

from __future__ import annotations

import json
import shutil

import numpy as np
import pyarrow.parquet as pq
import pytest
from tests.dataset.conftest import (
    BASELINE,
    calibration,
    CAMS,
    E_L,
    FX,
    H,
    LEAD,
    SHIFT,
    W,
    K_up,
    convert_fake,
    fake_open,
    fk,
    frame_rgb,
    make_recording,
    right_rgb,
    robot_log,
)

from raiden.dataset import extras as X
from raiden.dataset import spec, video
from raiden.dataset.check import check_lerobot
from raiden.dataset.convert import ConvertOptions, convert, find_recordings
from raiden.dataset.frames import interp_hold, interp_linear, table_to_numpy
from raiden.dataset.reader import Repo


def _psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return 99.0 if mse == 0 else 10 * np.log10(255.0**2 / mse)


def _upright_right(cam, i):
    img = right_rgb(cam, i)
    return np.ascontiguousarray(img[::-1, ::-1]) if cam == "right_wrist_camera" else img


IDS = [
    "HangMugs__russet_2026-09-10T12-12-17.174965",
    "ToastBread__taro_2026-09-08T11-16-52.805070",
    "ToastBread__taro_2026-09-08T11-20-01.000001",
]


# ── v3.0 ──────────────────────────────────────────────────────────────────────
def test_v3_layout_features_and_check(repo_v3):
    out, res = repo_v3
    assert res.ok, (res.failed, res.report.errors if res.report else None)
    assert res.episodes == IDS  # successes only, in find_recordings' order
    info = json.loads((out / "meta/info.json").read_text())
    assert info["codebase_version"] == "v3.0" and info["total_episodes"] == 3
    f = info["features"]
    for cam in CAMS:
        assert f[f"observation.images.{cam}"]["shape"] == [H, W, 3]
        assert f[f"observation.images.{cam}_right_eye"]["info"]["video.codec"] == "av1"
        assert f[f"observation.extrinsics.{cam}"]["shape"] == [16]
    assert f["observation.state"]["names"] == spec.JOINT_NAMES
    assert "control_source" not in f  # no HG-DAgger recording
    assert not (out / ".raiden_convert").exists()
    assert (out / "README.md").exists()
    rep = check_lerobot(out, public=True)
    assert rep.ok, rep.errors
    # the colour gate passes: every stream is BT.601
    assert not any("BT.601" in w for w in rep.warnings)
    for p in (out / "videos").rglob("*.mp4"):
        assert video.probe(p).colorspace == "bt601"


def test_v3_grid_vectors_and_poses(repo_v3, raw_root, kin):
    out, _ = repo_v3
    repo = Repo(out)
    ep = repo.episode("ToastBread__taro_2026-09-08T11-16-52.805070")
    n = ep.num_frames
    robot = robot_log(24, 0)
    ft = pq.read_table(out / X.FRAME_TIMES_DIR / f"{ep.episode_id}.parquet")
    grid = table_to_numpy(ft, "timestamp_ns")
    t = robot["timestamps"]
    # every frame inside the robot log; the LEAD slots before it dropped
    assert (grid >= t[0]).all() and (grid <= t[-1]).all()
    # the first 2 of the LEAD slots fall before the robot log
    assert n == 24 + LEAD - 2
    assert ep.record["quality"]["slots_outside_robot_log_dropped"] == 2
    q = ep.column("observation.state")
    want = interp_linear(
        grid,
        t,
        np.c_[robot["follower_l_joint_pos_7d"], robot["follower_r_joint_pos_7d"]],
    )
    assert np.array_equal(q, want.astype(np.float32))
    cmd = ep.column("action")
    want = interp_hold(
        grid, t, np.c_[robot["follower_l_joint_cmd"], robot["follower_r_joint_cmd"]]
    )
    assert np.array_equal(cmd, want.astype(np.float32))
    # EE poses: FK at grasp_site
    ee = ep.column("observation.ee_pose")
    for i in (0, n // 2, n - 1):
        assert np.allclose(ee[i, :3], fk(kin, q[i, :6])[:3, 3], atol=1e-5)
    # the left wrist camera: FK at its own capture time . the hand-eye (the legacy snapshot in
    # the runtime frame); the motion between two frames does not depend on the snapshot's frame
    from raiden.dataset.geometry import hand_eye, normalize_calibration

    E = hand_eye(normalize_calibration(calibration()), "left_wrist_camera")[0]
    tl = table_to_numpy(ft, "ts_ns.left_wrist_camera")
    ql = interp_linear(tl, t, robot["follower_l_joint_pos"])
    T = ep.extrinsics("left_wrist_camera")
    for i in (0, n - 1):
        assert np.allclose(T[i], fk(kin, ql[i]) @ E, atol=1e-5)
    a = np.linalg.inv(fk(kin, ql[0]) @ E_L) @ (fk(kin, ql[-1]) @ E_L)
    b = np.linalg.inv(T[0]) @ T[-1]
    assert np.allclose(a[:3, :3], b[:3, :3], atol=1e-5)
    # intrinsics: the upright K (right wrist: cx, cy rotated)
    for cam in CAMS:
        K = ep.intrinsics(cam)
        k = K_up(cam)
        assert np.allclose([K[0, 0], K[0, 2], K[1, 2]], [k["fx"], k["cx"], k["cy"]])
    sc = ep.stereo_calib("right_wrist_camera")
    assert sc["fx_px"] == FX and sc["baseline_m"] == BASELINE and sc["rotated_180"]


def test_v3_both_eyes_from_one_decode(repo_v3):
    out, _ = repo_v3
    repo = Repo(out)
    ep = repo.episode(2)  # the second ToastBread recording (one dropped scene frame)
    ft = pq.read_table(out / X.FRAME_TIMES_DIR / f"{ep.episode_id}.parquet")
    rec = ep.record
    captured = {}
    for cam in CAMS:
        runs = rec["cameras"][cam]["rgb"]["source"]["frames"]
        # source frames (positions in the camera file); scene_camera's file lacks capture 9
        pos = [s + j for _, s, ln in runs for j in range(ln)]
        assert len(pos) == ep.num_frames
        src = [k + int(cam == "scene_camera" and k >= 9) for k in pos]
        captured[cam] = src
        assert (
            9 not in src
        )  # the slot of the dropped capture is skipped by every camera
        for i in (0, ep.num_frames // 2, ep.num_frames - 1):
            left = ep.frame(f"observation.images.{cam}", i)
            right = ep.frame(f"observation.images.{cam}_right_eye", i)
            # 4:2:0 AV1 of a tiny synthetic texture with hard edges: ~27-30 dB. Each eye is
            # its own source frame (not a neighbour's, not the other eye's)
            j = src[i]
            own_l, own_r = (
                _psnr(left, frame_rgb(cam, j)),
                _psnr(right, _upright_right(cam, j)),
            )
            assert own_l > 24 and own_r > 24, (cam, i, own_l, own_r)
            for other in (j - 1, j + 1):
                assert own_l > _psnr(left, frame_rgb(cam, other)) + 1, (cam, i)
                assert own_r > _psnr(right, _upright_right(cam, other)) + 1, (cam, i)
            assert own_r > _psnr(right, frame_rgb(cam, j)) + 1, (cam, i)
        st = rec["cameras"][cam]["stereo"]
        assert st["pairing_id"] == rec["cameras"][cam]["rgb"]["pairing_id"]
        assert abs(rec["cameras"][cam]["rgb"]["check"]["max_abs_shift_px"][1]) < 0.1
    # every frame holds the same capture of every camera
    assert all(captured[c] == captured["ego_camera"] for c in CAMS)
    ts = {c: table_to_numpy(ft, f"ts_ns.{c}") for c in CAMS}
    assert max(np.abs(ts[c] - ts["ego_camera"]).max() for c in CAMS) < 17e6
    assert np.diff(ts["ego_camera"]).max() > 1.5e9 / 30  # the gap


def test_v3_extras_card_and_privacy(repo_v3):
    out, _ = repo_v3
    assert X.public_copy({"nested": {"operator_name": "Alice"}}) == {"nested": {}}
    rinfo = json.loads((out / X.INFO_JSON).read_text())
    assert rinfo["export"]["color"] == "bt601" and rinfo["export"]["stereo"]
    recs = X.read_records(out)
    assert [r["episode_id"] for r in recs] == IDS
    r = recs[1]
    assert (
        r["is_success"]
        and r["station"] == "taro"
        and r["operator_id"].startswith("op_")
    )
    assert r["provenance"]["raw_sha256"]["robot_data.npz"]
    assert (out / X.CALIBRATION_DIR / f"{r['calib_id']}.json").exists()
    assert (out / X.ROBOT_LOGS_DIR / f"{r['episode_id']}.parquet").exists()
    text = "".join(p.read_text() for p in (out / "meta").rglob("*.json*"))
    assert "Alice" not in text and "s3://" not in text and "/tmp/" not in text
    card = (out / "README.md").read_text()
    assert "v3.0" in card and "BT.601" in card and "rd convert --robot-logs" in card
    assert "Depth from the stereo pairs" in card
    tasks = json.loads((out / X.TASKS_JSON).read_text())
    assert [t["raiden_task"] for t in tasks] == ["HangMugs", "ToastBread"]
    rows = pq.read_table(next((out / "meta/episodes").rglob("*.parquet"))).to_pylist()
    assert [x["episode_id"] for x in rows] == IDS
    assert json.loads(rows[0]["raiden/stereo"])["ego_camera"]["baseline_m"] == BASELINE


# ── v2.1 ──────────────────────────────────────────────────────────────────────
def test_v21_same_content(repo_v3, repo_v21):
    (o3, _), (o21, res) = repo_v3, repo_v21
    assert res.ok, (res.failed, res.report.errors if res.report else None)
    info = json.loads((o21 / "meta/info.json").read_text())
    assert info["codebase_version"] == "v2.1" and info["total_videos"] == 3 * 8
    lines = [
        json.loads(x) for x in (o21 / "meta/episodes.jsonl").read_text().splitlines()
    ]
    assert [x["episode_id"] for x in lines] == IDS
    assert "raiden/stereo" in lines[0] and "raiden/intrinsics" in lines[0]
    r3, r21 = Repo(o3), Repo(o21)
    for k in range(3):
        a, b = r3.episode(k), r21.episode(k)
        for col in (
            "observation.state",
            "action",
            "observation.ee_pose",
            "observation.extrinsics.right_wrist_camera",
        ):
            assert np.array_equal(a.column(col), b.column(col))
        for key in r3.video_keys:
            # the same encode: v2.1 holds the file, v3.0 its segment of the concatenation
            assert np.array_equal(a.frame(key, 1), b.frame(key, 1))
    assert "v2.1" in (o21 / "README.md").read_text()
    assert "lerobot.common.datasets" in (o21 / "README.md").read_text()


# ── selection, labels, other camera formats ──────────────────────────────────
def test_failures_and_selection(raw_root, tmp_path):
    res = convert_fake(
        raw_root, tmp_path / "all", include_failures=True, tasks=["HangMugs"]
    )
    assert res.ok, res.report.errors
    rows = Repo(tmp_path / "all").rows
    assert [r["raiden/is_success"] for r in rows] == [True, False]
    res = convert_fake(raw_root, tmp_path / "one", episodes=["ToastBread/0001"])
    assert res.episodes == ["ToastBread__taro_2026-09-08T11-20-01.000001"]
    with pytest.raises(KeyError, match="no recordings named"):
        find_recordings(raw_root, None, ["nope"])
    with pytest.raises(ValueError, match="no recordings to convert"):
        convert_fake(raw_root, tmp_path / "none", episodes=["HangMugs/0001"])
    with pytest.raises(FileExistsError):
        convert_fake(raw_root, tmp_path / "all")


def test_dagger_labels(tmp_path):
    make_recording(
        tmp_path, "Mugs", "0000", "2026-10-01T10:00:00.000000", n=30, dagger=True
    )
    make_recording(tmp_path, "Mugs", "0001", "2026-10-01T10:05:00.000000", n=20, seed=4)
    res = convert_fake(tmp_path, tmp_path / "lr", include_failures=True)
    assert res.ok, res.report.errors
    repo = Repo(tmp_path / "lr")
    assert repo.info["features"]["is_intervention"]["dtype"] == "bool"
    ep = repo.episode(0)
    cs = ep.column("control_source").reshape(-1)
    assert set(np.unique(cs)) == {0, 1}
    assert np.array_equal(ep.column("is_intervention").reshape(-1), cs == 1)
    assert ep.record["dagger"]["intervention_frames"] == int((cs == 1).sum())
    assert ep.record["status"] == "success"  # the rollout's verdict
    assert (repo.episode(1).column("control_source") == 0).all()  # teleop: all policy


def test_bag_and_simcam_recordings(tmp_path, monkeypatch):
    """RealSense .bag and raiden-sim .simcam cameras: colour only (no right eye), through the
    real camera_files / open_stream routing."""
    from raiden.dataset import sources as S

    opened = []

    def route(path, name, stereo):
        opened.append(path.suffix)
        return fake_open(path, name, stereo)

    monkeypatch.setattr(S, "_realsense", lambda p, n, s: route(p, n, s))
    monkeypatch.setattr(
        S,
        "_openers",
        lambda: {
            "svo2": lambda p, n, s: route(p, n, s),
            "bag": S._realsense,
            "simcam": lambda p, n, s: route(p, n, s),
        },
    )
    ext = {"ego_camera": "simcam", "scene_camera": "simcam", "left_wrist_camera": "bag"}
    make_recording(
        tmp_path,
        "Sim",
        "0000",
        "2026-11-01T09:00:00.000000",
        station="sim-abc",
        n=20,
        ext=ext,
        rs_offsets={"left_wrist_camera": 2_000_000},
    )
    recs = find_recordings(tmp_path)
    assert {c: p.suffix for c, p in recs[0].cameras.items()}["ego_camera"] == ".simcam"
    res = convert(recs, tmp_path / "lr", ConvertOptions(), log=lambda *a: None)
    assert res.ok, (res.failed, res.report.errors if res.report else None)
    assert sorted(set(opened)) == [".bag", ".simcam", ".svo2"]
    repo = Repo(tmp_path / "lr")
    keys = repo.video_keys
    assert "observation.images.right_wrist_camera_right_eye" in keys  # the ZED one
    assert not any(k.endswith("_right_eye") and "ego" in k for k in keys)
    cams = json.loads((tmp_path / "lr" / X.INFO_JSON).read_text())["cameras"]
    assert cams["ego_camera"]["kind"] == "simcam"
    assert cams["left_wrist_camera"]["kind"] == "realsense"
    # the RealSense clock offset is applied: the camera is back on the robot clock
    ep = repo.episode(0)
    assert ep.record["quality"]["max_sync_skew_ms"] < 17


def test_check_catches(repo_v3, tmp_path):
    out, _ = repo_v3

    def copy(name):
        d = tmp_path / name
        shutil.copytree(out, d)
        return d

    # a BT.709-tagged stream: a warning, an error in the public gate
    d = copy("bt709")
    key = "observation.images.ego_camera"
    p = next((d / "videos" / key).rglob("*.mp4"))
    src = video.VideoReader(p)
    frames = [src.get(i) for i in range(len(src))]
    src.close()
    with video.VideoWriter(p.with_suffix(".tmp.mp4"), W, H, color="bt709") as w:
        for f in frames:
            w.write_rgb(f)
    p.with_suffix(".tmp.mp4").replace(p)
    assert any("not BT.601-tagged" in w for w in check_lerobot(d).warnings)
    assert any("not BT.601-tagged" in e for e in check_lerobot(d, public=True).errors)
    # a duplicated recording id, an operator's name in the card
    import pyarrow as pa

    d = copy("ids")
    p = next((d / "meta/episodes").rglob("*.parquet"))
    t = pq.read_table(p)
    rows = t.to_pylist()
    rows[1]["episode_id"] = rows[0]["episode_id"]
    pq.write_table(pa.Table.from_pylist(rows, schema=t.schema), p)
    (d / "README.md").write_text(
        (d / "README.md").read_text() + "\nrecorded by Alice\n"
    )
    rep = check_lerobot(d, public=True, forbid=["Alice"])
    errs = "\n".join(rep.errors)
    assert "duplicate episode_id" in errs and "forbidden string" in errs
    # A constant offset preserves contiguity within the last episode but breaks global indexing.
    d = copy("indices")
    p = next((d / "data").rglob("*.parquet"))
    t = pq.read_table(p)
    index = table_to_numpy(t, "index").copy()
    index[table_to_numpy(t, "episode_index") == 2] += 10
    ts = table_to_numpy(t, "timestamp").copy()
    ts[0] = np.nan
    for name, values in (("index", index), ("timestamp", ts)):
        t = t.set_column(
            t.schema.get_field_index(name), t.schema.field(name), pa.array(values)
        )
    pq.write_table(t, p)
    errors = check_lerobot(d, public=True, decode=False).errors
    assert any("index is not contiguous" in e for e in errors)
    assert any("timestamp !=" in e for e in errors)
    # a NaN state
    d = copy("nan")
    p = next((d / "data").rglob("*.parquet"))
    t = pq.read_table(p)
    q = table_to_numpy(t, "observation.state").copy()
    q[3, 2] = np.nan
    col = pa.FixedSizeListArray.from_arrays(pa.array(q.reshape(-1), pa.float32()), 14)
    t = t.set_column(
        t.schema.get_field_index("observation.state"),
        t.schema.field("observation.state"),
        col,
    )
    pq.write_table(t, p)
    assert any("observation.state has NaN" in e for e in check_lerobot(d).errors)


def test_stereo_off_and_cameras(raw_root, tmp_path):
    res = convert_fake(
        raw_root,
        tmp_path / "mono",
        stereo=False,
        cameras=["ego_camera", "left_wrist_camera"],
        tasks=["ToastBread"],
    )
    assert res.ok, res.report.errors
    repo = Repo(tmp_path / "mono")
    assert repo.video_keys == [
        "observation.images.ego_camera",
        "observation.images.left_wrist_camera",
    ]
    assert "raiden/stereo" not in repo.rows[0]


def test_right_eye_disparity_survives_the_encode(repo_v3):
    """The pair as the stereo models take it (pair_for_matching) has disparity SHIFT."""
    from raiden.dataset.depth import pair_for_matching

    ep = Repo(repo_v3[0]).episode(0)
    for cam in ("ego_camera", "right_wrist_camera"):
        sc = ep.stereo_calib(cam)
        left, right = pair_for_matching(
            ep.frame(f"observation.images.{cam}", 3),
            ep.frame(f"observation.images.{cam}_right_eye", 3),
            sc["rotated_180"],
        )
        err = [
            np.abs(
                left[:, 12:-12].astype(float) - np.roll(right, d, axis=1)[:, 12:-12]
            ).mean()
            for d in range(0, 8)
        ]
        assert int(np.argmin(err)) == SHIFT, (cam, err)


def test_free_running_cameras(tmp_path, monkeypatch):
    """ZED cameras run at their own phase: here the four are spread over 26 ms of a 33 ms frame
    (like taro's), so no instant has all four within half a frame of the latest. Each frame is
    the reference (ego) capture with every other camera's nearest capture, every ego frame inside
    the robot log becomes a frame and no capture is used twice."""
    from tests.dataset import conftest

    monkeypatch.setattr(
        conftest,
        "OFFSETS",
        {
            "ego_camera": 0,
            "scene_camera": 13_700_000,
            "left_wrist_camera": 25_900_000,
            "right_wrist_camera": 19_300_000,
        },
    )
    make_recording(tmp_path, "Toast", "0000", "2026-09-08T11:16:52.805070", n=30)
    res = convert_fake(tmp_path, tmp_path / "lr", robot_logs=True)
    assert res.ok, (res.failed, res.report.errors if res.report else None)
    ep = Repo(tmp_path / "lr").episode(0)
    ft = pq.read_table(tmp_path / "lr" / X.FRAME_TIMES_DIR / f"{ep.episode_id}.parquet")
    robot_t = robot_log(30)["timestamps"]
    ego = conftest.camera_times(30)["ego_camera"]
    inside = ego[(ego >= robot_t[0]) & (ego <= robot_t[-1])]
    assert np.array_equal(table_to_numpy(ft, "timestamp_ns"), inside)
    for cam in CAMS:
        t = table_to_numpy(ft, f"ts_ns.{cam}")
        assert np.abs(t - inside).max() <= 1e9 / 60
        assert (np.diff(t) > 0).all()
        runs = ep.record["cameras"][cam]["rgb"]["source"]["frames"]
        assert len(runs) == 1  # consecutive captures
    assert table_to_numpy(ft, "sync_skew_ms").max() < 16.7


def test_frame_rate_of_the_recording(tmp_path):
    """A 15 fps recording (raiden-sim's default) is a 15 fps dataset; mixed rates are refused."""
    make_recording(tmp_path, "Sim", "0000", "2026-11-01T09:00:00.000000", n=12, fps=15)
    res = convert_fake(tmp_path, tmp_path / "lr")
    assert res.ok, (res.failed, res.report.errors if res.report else None)
    repo = Repo(tmp_path / "lr")
    assert repo.info["fps"] == 15
    assert (
        repo.info["features"]["observation.images.ego_camera"]["info"]["video.fps"]
        == 15
    )
    ep = repo.episode(0)
    assert np.allclose(ep.column("timestamp"), np.arange(ep.num_frames) / 15)
    p, _ = ep.video_file("observation.images.ego_camera")
    inf = video.probe(p)
    assert np.allclose(np.diff(inf.pts * float(inf.time_base)), 1 / 15)
    make_recording(tmp_path, "Sim", "0001", "2026-11-01T09:10:00.000000", n=12, fps=30)
    with pytest.raises(ValueError, match="different frame rates"):
        convert_fake(tmp_path, tmp_path / "lr2")


def test_parallel_jobs_keep_the_order(raw_root, repo_v3, tmp_path):
    """--jobs 2: recordings converted in spawned worker processes, added in order; the same
    repo as one process writes."""
    recs = find_recordings(raw_root)
    res = convert(
        recs,
        tmp_path / "lr",
        ConvertOptions(jobs=2, robot_logs=True),
        log=lambda *a: None,
        open_stream=fake_open,
    )
    assert res.ok, (res.failed, res.report.errors if res.report else None)
    a, b = Repo(repo_v3[0]), Repo(tmp_path / "lr")
    assert a.episode_ids == b.episode_ids == IDS
    for k in range(3):
        assert np.array_equal(
            a.episode(k).column("observation.state"),
            b.episode(k).column("observation.state"),
        )
        key = "observation.images.scene_camera_right_eye"
        assert np.array_equal(a.episode(k).frame(key, 2), b.episode(k).frame(key, 2))


@pytest.mark.parametrize("jobs", [1, 2])
def test_episode_id_cannot_escape_staging(tmp_path, jobs):
    raw = make_recording(tmp_path)
    meta = raw / "metadata.json"
    data = json.loads(meta.read_text())
    data["task_name"] = "../outside"
    meta.write_text(json.dumps(data))
    out = tmp_path / "lr"
    with pytest.raises(ValueError, match="episode id"):
        convert_fake(tmp_path, out, jobs=jobs, robot_logs=True)
    assert not out.exists()


def test_existing_staging_is_preserved(raw_root, tmp_path):
    out = tmp_path / "lr"
    staging = out / ".raiden_convert"
    staging.mkdir(parents=True)
    marker = staging / "keep"
    marker.write_text("earlier run")
    with pytest.raises(FileExistsError):
        convert_fake(raw_root, out)
    assert marker.read_text() == "earlier run"


def test_partial_write_aborts_conversion(raw_root, tmp_path, monkeypatch):
    from raiden.dataset import lerobot

    out = tmp_path / "lr"
    move = shutil.move
    calls = 0

    def fail_second_move(src, dst):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("cannot stage second video")
        return move(src, dst)

    monkeypatch.setattr(lerobot.shutil, "move", fail_second_move)
    with pytest.raises(OSError, match="cannot stage second video"):
        convert_fake(raw_root, out, cameras=["ego_camera"])
    assert calls == 2
    assert not (out / "meta/info.json").exists()
    assert not (out / ".raiden_convert").exists()


def test_unreadable_camera_is_named(tmp_path):
    # a camera file that opens but gives no frame (TRI-ML/raiden#8's truncated svo2)
    raw = tmp_path / "data"
    make_recording(raw, drop={"left_wrist_camera": list(range(200))})
    logged = []
    from raiden.dataset.convert import ConvertOptions, convert, find_recordings

    with pytest.raises(RuntimeError, match="no episode converted"):
        convert(
            find_recordings(raw),
            tmp_path / "lr",
            ConvertOptions(),
            log=logged.append,
            open_stream=fake_open,
        )
    fail = [m for m in logged if "FAIL" in m]
    assert fail and "no frame could be read from left_wrist_camera" in fail[0]
