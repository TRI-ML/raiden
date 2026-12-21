"""Synthetic raw recordings for the rd convert tests: the layout rd record writes
(metadata.json, robot_data.npz, calibration_results.json, cameras/<cam>.<ext>) with a fake camera
reader, so no ZED SDK, RealSense SDK or raiden-sim is needed.

Each camera file holds a small JSON spec (kind, capture times, dropped frames) that
:class:`FakeStream` plays back: a textured left image per frame (:func:`frame_rgb`, upright) in the
sensor's orientation (the right wrist camera is mounted upside down, so its sensor image is
rotated by 180 degrees) and, for ZED cameras, a right eye = the sensor image shifted SHIFT px to
the left, so a correctly oriented pair has disparity SHIFT everywhere.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pytest
from scipy.spatial.transform import Rotation as Rot

pytest.importorskip("av", reason="raiden.dataset needs PyAV")
pytest.importorskip("pyarrow")

from raiden.dataset import sources as S  # noqa: E402

W, H = 96, 64
FPS = 30
T0 = 1_788_302_284_000_000_000  # 2026-09-01T22:38:04Z
CAMS = ["ego_camera", "left_wrist_camera", "right_wrist_camera", "scene_camera"]
ROLES = {
    "ego_camera": "scene",
    "scene_camera": "scene",
    "left_wrist_camera": "left_wrist",
    "right_wrist_camera": "right_wrist",
}
FX, BASELINE, SHIFT = 60.0, 0.12, 3
Q_L = np.array([-0.30, 1.10, 0.90, -0.40, 0.25, 0.30])
Q_R = np.array([0.20, 0.80, 1.20, 0.30, -0.35, -0.50])
#: camera clock offsets (ns) against the ego camera
OFFSETS = {
    "ego_camera": 0,
    "scene_camera": 3_000_000,
    "left_wrist_camera": -5_000_000,
    "right_wrist_camera": 8_000_000,
}
#: the cameras start this many frames before the robot log (those slots are dropped)
LEAD = 3


def T_of(rv, t):
    T = np.eye(4)
    T[:3, :3] = Rot.from_rotvec(rv).as_matrix()
    T[:3, 3] = t
    return T


E_L = T_of([0.02, -0.03, 1.55], [-0.13, -0.003, -0.114])
E_R = T_of([-0.01, 0.04, -1.60], [-0.12, 0.004, -0.110])
T_RL = T_of([0.003, -0.002, 0.004], [0.004, -0.585, 0.003])  # right base in left base
T_EGO = T_of([2.2, 0.1, -1.4], [0.05, -0.29, 0.62])
T_SCENE = T_of([2.0, -0.2, 1.4], [0.68, -0.30, 0.45])


def _rec(T):
    return {
        "success": True,
        "rotation_matrix": T[:3, :3].tolist(),
        "translation_vector": T[:3, 3].tolist(),
    }


def calibration() -> dict:
    """A legacy-frame (pre-base_frame) snapshot like the September recordings carry."""
    return {
        "version": "1.0",
        "coordinate_frame": "left_arm_base",
        "cameras": {
            "left_wrist_camera": {
                "type": "wrist_one_shot",
                "arm": "left",
                "capture_joint_state": list(Q_L) + [0.9],
                "hand_eye_calibration": {
                    **_rec(E_L),
                    "reference_frame": "left_grasp_site",
                },
            },
            "right_wrist_camera": {
                "type": "wrist_one_shot",
                "arm": "right",
                "capture_joint_state": list(Q_R) + [0.9],
                "hand_eye_calibration": {
                    **_rec(E_R),
                    "reference_frame": "right_grasp_site",
                },
            },
            "ego_camera": {"extrinsics": _rec(T_EGO)},
            "scene_camera": {"extrinsics": _rec(T_SCENE)},
        },
        "bimanual_transform": {"right_base_to_left_base": np.linalg.inv(T_RL).tolist()},
    }


def robot_log(
    n_frames: int, seed: int = 0, dagger: bool = False, fps: int = FPS
) -> dict:
    """~100 Hz log from T0 - 40 ms to past the last frame, the arrays of robot_data.npz."""
    rng = np.random.default_rng(seed)
    dur = n_frames / fps
    t = T0 - 40_000_000 + np.arange(int((dur + 0.1) * 100)) * 10_000_000
    s = (t - T0) / 1e9
    ql = Q_L + 0.3 * np.sin(2 * np.pi * 0.4 * s[:, None] + np.arange(6))
    qr = Q_R + 0.3 * np.cos(2 * np.pi * 0.3 * s[:, None] + np.arange(6))
    gl = (0.5 + 0.45 * np.sin(2 * np.pi * 0.25 * s))[:, None]
    gr = (0.5 + 0.45 * np.cos(2 * np.pi * 0.25 * s))[:, None]
    lead = 3
    out = {
        "timestamps": t.astype(np.int64),
        "leader_l_joint_pos": ql + 0.01,
        "leader_r_joint_pos": qr - 0.01,
        "follower_l_joint_pos": ql,
        "follower_r_joint_pos": qr,
        "follower_l_joint_vel": np.gradient(ql, axis=0) * 100,
        "follower_r_joint_vel": np.gradient(qr, axis=0) * 100,
        "follower_l_joint_eff": rng.normal(size=ql.shape),
        "follower_r_joint_eff": rng.normal(size=qr.shape),
        "follower_l_gripper_pos": gl,
        "follower_r_gripper_pos": gr,
        "follower_l_gripper_vel": np.gradient(gl, axis=0) * 100,
        "follower_r_gripper_vel": np.gradient(gr, axis=0) * 100,
        "follower_l_gripper_eff": rng.normal(size=gl.shape),
        "follower_r_gripper_eff": rng.normal(size=gr.shape),
        "follower_l_joint_pos_7d": np.c_[ql, gl].astype(np.float32),
        "follower_r_joint_pos_7d": np.c_[qr, gr].astype(np.float32),
        "follower_l_joint_cmd": np.roll(np.c_[ql, gl], -lead, axis=0).astype(
            np.float32
        ),
        "follower_r_joint_cmd": np.roll(np.c_[qr, gr], -lead, axis=0).astype(
            np.float32
        ),
    }
    if dagger:
        cs = np.zeros(len(t), dtype=np.int8)
        cs[len(t) // 3 : 2 * len(t) // 3] = 1
        out["control_source"] = cs
    return out


def camera_times(n: int, seed: int = 0, fps: int = FPS) -> Dict[str, np.ndarray]:
    """Capture times of n + LEAD frames per camera, the first LEAD before the robot log."""
    rng = np.random.default_rng(seed + 1)
    k = np.arange(n + LEAD) - LEAD
    grid = T0 + np.round(k * 1e9 / fps + rng.normal(0, 2e5, len(k))).astype(np.int64)
    return {c: grid + OFFSETS[c] for c in CAMS}


def frame_rgb(cam: str, i: int) -> np.ndarray:
    """The upright RGB image of source frame i (what the dataset must hold)."""
    k = CAMS.index(cam) if cam in CAMS else 0
    yy, xx = np.mgrid[0:H, 0:W]
    r = (xx * 2 + i * 3 + 40 * k) % 256
    g = (yy * 3 + i) % 256
    b = (128 + 60 * np.sin((xx + yy + 2 * i) / 9.0)).astype(int)
    img = np.stack([r, g, b], -1).astype(np.uint8)
    x0 = (5 + 2 * i) % (W - 16)
    img[20:36, x0 : x0 + 16] = [250, 250, 30]
    return img


def sensor_rgb(cam: str, i: int) -> np.ndarray:
    up = frame_rgb(cam, i)
    return np.ascontiguousarray(up[::-1, ::-1]) if cam == "right_wrist_camera" else up


def right_rgb(cam: str, i: int) -> np.ndarray:
    """The right eye in the sensor's orientation: the sensor image SHIFT px to the left."""
    return np.ascontiguousarray(np.roll(sensor_rgb(cam, i), -SHIFT, axis=1))


def K_up(cam: str) -> dict:
    """The upright K the dataset must hold."""
    fx = 80.0 if "wrist" in cam else FX
    return {"fx": fx, "fy": fx, "cx": (W - 1) / 2 + 1.5, "cy": (H - 1) / 2 - 0.5}


class FakeStream(S.CameraStream):
    """Plays back a camera file's JSON spec (see the module docstring)."""

    def __init__(self, path: Path, name: str, stereo: bool = True):
        path = Path(path)
        spec = json.loads(
            (path / "fake.json").read_text() if path.is_dir() else path.read_text()
        )
        self.path, self.name, self.kind = path, name, spec["kind"]
        self.stereo = bool(stereo) and self.kind == "zed"
        self.ts = np.asarray(spec["ts"], dtype=np.int64)
        self.drop = set(spec.get("drop") or [])
        self.closed = False

    def intrinsics(self) -> dict:
        k = K_up(self.name)
        if (
            self.name == "right_wrist_camera"
        ):  # as recorded: before the 180-degree rotation
            k = {**k, "cx": (W - 1) - k["cx"], "cy": (H - 1) - k["cy"]}
        return {**k, "width": W, "height": H}

    def stereo_calib(self):
        return (FX, BASELINE) if self.kind == "zed" else None

    def num_frames(self) -> Optional[int]:
        return len(self.ts) - len(self.drop) if self.kind == "zed" else None

    def __iter__(self):
        for i, t in enumerate(self.ts):
            if i in self.drop:
                continue
            yield S.Frame(
                int(t),
                np.ascontiguousarray(sensor_rgb(self.name, i)[:, :, ::-1]),
                np.ascontiguousarray(right_rgb(self.name, i)[:, :, ::-1])
                if self.stereo
                else None,
            )

    def info(self) -> dict:
        return {"reader": "fake", "kind": self.kind}

    def close(self) -> None:
        self.closed = True


def fake_open(path, name, stereo=True) -> FakeStream:
    return FakeStream(path, name, stereo)


def make_recording(
    root: Path,
    task: str = "ToastBread",
    folder: str = "0000",
    ts: str = "2026-09-08T11:16:52.805070",
    station: str = "taro",
    n: int = 24,
    seed: int = 0,
    status: str = "success",
    dagger: bool = False,
    ext: Optional[Dict[str, str]] = None,
    drop: Optional[Dict[str, list]] = None,
    cameras=CAMS,
    calib: bool = True,
    rs_offsets: Optional[Dict[str, int]] = None,
    fps: int = FPS,
) -> Path:
    """``root/raw/<task>/<folder>/`` as rd record writes it (camera files: FakeStream specs)."""
    d = root / "raw" / task / folder
    (d / "cameras").mkdir(parents=True, exist_ok=True)
    ext = ext or {}
    times = camera_times(n, seed, fps)
    for c in cameras:
        e = ext.get(c, "svo2")
        kind = {"svo2": "zed", "bag": "realsense"}.get(e, e)
        t = times[c] - (rs_offsets or {}).get(c, 0)
        spec = {"kind": kind, "ts": t.tolist(), "drop": (drop or {}).get(c, [])}
        p = d / "cameras" / f"{c}.{e}"
        if e == "simcam":  # raiden-sim writes a directory
            p.mkdir(exist_ok=True)
            (p / "fake.json").write_text(json.dumps(spec))
        else:
            p.write_text(json.dumps(spec))
    np.savez(d / "robot_data.npz", **robot_log(n, seed, dagger, fps))
    if calib:
        (d / "calibration_results.json").write_text(json.dumps(calibration()))
    meta = {
        "task_name": task,
        "task_instruction": f"do {task}",
        "timestamp": ts,
        "duration_s": n / fps,
        "camera_fps": fps,
        "station_name": station,
        "teacher_name": "Alice",
        "status": status,
        "control": "dagger" if dagger else "leader",
        "gripper": "finray",
        "cameras": list(cameras),
        "camera_config": {
            c: {"serial": 1000 + i, "type": "zed", "role": ROLES[c]}
            for i, c in enumerate(cameras)
        },
    }
    if dagger:
        meta.update(episode_kind="dagger", intervention_ratio=0.33, verdict="success")
        meta["status"] = "pending"
    if rs_offsets:
        meta["realsense_clock_offsets"] = rs_offsets
    (d / "metadata.json").write_text(json.dumps(meta, indent=1))
    return d


@pytest.fixture(scope="session")
def kin():
    try:
        from raiden.dataset.geometry import get_kinematics

        return get_kinematics()
    except Exception as e:  # pragma: no cover
        pytest.skip(f"i2rt unavailable: {e}")


def fk(kin, q6) -> np.ndarray:
    q = np.zeros(kin._configuration.model.nq)
    q[:6] = q6
    return np.asarray(kin.fk(q), dtype=np.float64)


@pytest.fixture(scope="session")
def raw_root(tmp_path_factory):
    """Two ToastBread recordings + one HangMugs recording (one with a dropped scene frame) and a
    failed one, all ZED (stereo)."""
    base = tmp_path_factory.mktemp("rec")
    make_recording(
        base, "ToastBread", "0000", "2026-09-08T11:16:52.805070", n=24, seed=0
    )
    make_recording(
        base,
        "ToastBread",
        "0001",
        "2026-09-08T11:20:01.000001",
        n=20,
        seed=1,
        drop={"scene_camera": [9]},
    )
    make_recording(
        base,
        "HangMugs",
        "0000",
        "2026-09-10T12:12:17.174965",
        station="russet",
        n=22,
        seed=2,
    )
    make_recording(
        base,
        "HangMugs",
        "0001",
        "2026-09-10T12:20:00.000000",
        n=18,
        seed=3,
        status="failure",
        station="russet",
    )
    return base


def convert_fake(root: Path, out: Path, **kw):
    """rd convert of every recording under ``root`` with the fake reader."""
    from raiden.dataset.convert import ConvertOptions, convert, find_recordings

    tasks = kw.pop("tasks", None)
    episodes = kw.pop("episodes", None)
    recs = find_recordings(root, tasks, episodes)
    opts = ConvertOptions(**kw)
    return convert(recs, out, opts, log=lambda *a: None, open_stream=fake_open)


@pytest.fixture(scope="session")
def repo_v3(raw_root, tmp_path_factory):
    out = tmp_path_factory.mktemp("lr") / "v3"
    res = convert_fake(raw_root, out, robot_logs=True)
    return out, res


@pytest.fixture(scope="session")
def repo_v21(raw_root, tmp_path_factory):
    out = tmp_path_factory.mktemp("lr") / "v21"
    res = convert_fake(raw_root, out, format="v2.1", robot_logs=True)
    return out, res
