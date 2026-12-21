"""``rd convert``: raw recordings -> a LeRobot dataset (v3.0 by default, or v2.1) with Raiden's extras.

One recording (``data/raw/<task>/<rec>/``, the layout ``rd record`` writes) becomes one episode:

1. **Cameras, decoded once.** Every camera file is opened (:mod:`raiden.dataset.sources`) and all
   are decoded together, in capture order: every frame of the reference camera (ego) is a slot,
   with each other camera's frame captured nearest to it (within half a frame, 16.7 ms; a
   camera that dropped that frame skips the slot, no frame is used twice). Slots outside the
   robot log are dropped. The reference camera's capture time is the frame time; every camera
   keeps its own (``raiden/frame_times``).
2. **Videos.** The left eye (ZED: rectified by the SDK) becomes ``observation.images.<cam>``, the
   right eye of the same grab ``observation.images.<cam>_right_eye`` (ZED, ``stereo``), both
   upright (``right_wrist_camera`` rotated by 180 degrees) and encoded once with the AV1 preset
   (SVT-AV1 preset 6, CRF 26, a keyframe every 30 frames) in BT.601 (``spec.COLOR``). Five frames
   per stream are decoded back and compared with the eye they came from (|dy| < 0.1 px).
3. **Vectors** on the frame grid (:func:`raiden.dataset.frames.build_frame_table`): measured
   joints (linear interpolation of the ~100 Hz log), commands (the last command at or before the
   frame), EE poses (FK at ``grasp_site``) and every camera's pose per frame (wrists: FK at the
   camera's own capture time and the hand-eye), all in the left arm's base frame; HG-DAgger's
   per-frame ``control_source`` / ``is_intervention`` when the recording has them.
4. **Labels** from ``metadata.json``: status / ``is_success`` (only successes are converted unless
   ``include_failures``), task, instruction, station, control, gripper, operator pseudonym.

:func:`convert` writes the episodes into one LeRobot repo (:mod:`raiden.dataset.lerobot`), the
extras (:mod:`raiden.dataset.extras`), the dataset card (:mod:`raiden.dataset.card`), and runs the
check (:mod:`raiden.dataset.check`). Episodes are converted in parallel processes (``jobs``),
staged under ``<out>/.raiden_convert/`` and added to the repo in order.
"""

from __future__ import annotations

import collections
import datetime
import hashlib
import hmac
import json
import os
import shutil
import time
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Deque, Dict, Iterator, List, Optional, Sequence, Union

import numpy as np

from raiden.dataset import geometry, spec, video
from raiden.dataset import depth as dmod
from raiden.dataset import sources as S

#: capture times below this are not Unix ns (hardware counters): aligned by first frame instead
_WALL_CLOCK_MIN_NS = 1_577_836_800_000_000_000  # 2020-01-01
STAGING_DIR = ".raiden_convert"
FORMATS = ("v3", "v2.1")
#: the frames per stream decoded back after encoding and compared with the source eye
CHECK_FRAMES = 5


@dataclass
class ConvertOptions:
    format: str = "v3"  # v3 (LeRobot v3.0) | v2.1
    cameras: Optional[List[str]] = None  # default: every camera of the first recording
    stereo: bool = True  # ZED cameras: also write the right eye (<cam>_right_eye)
    include_failures: bool = (
        False  # also convert failed / pending / unlabelled recordings
    )
    robot_logs: bool = False  # raiden/robot_logs + raiden/frame_times
    jobs: int = 1  # recordings converted in parallel (processes)
    color: str = spec.COLOR  # bt601 (the default) | bt709
    codec: str = spec.DEFAULT_RGB_CODEC  # spec.RGB_PRESETS key
    crf: Optional[int] = None
    command_interp: str = spec.DEFAULT_COMMAND_INTERP
    #: |capture time - the reference camera's| a frame may have (default: half a frame)
    sync_tolerance_ms: Optional[float] = None
    #: HMAC key of the operator pseudonyms (default: $RAIDEN_DATASET_SALT, else a fixed key)
    operator_salt: Optional[str] = None
    repo_id: Optional[str] = None  # <org>/<name> the card's snippets use
    card: bool = True
    check: bool = True
    #: strings the check must not find in meta/ or the card (e.g. the operators' names)
    forbid: Sequence[str] = ()
    #: task -> {"original": [...], "randomized": [...]} (language_annotations.yaml)
    annotations: Optional[Dict[str, dict]] = None
    #: episode_id -> labels that override / extend metadata.json (e.g. the release's split)
    labels: Optional[Dict[str, dict]] = None
    extra_info: Dict[str, object] = field(default_factory=dict)
    #: ``prepare(recording)``: a context manager around each recording's conversion (e.g. fetch
    #: its camera files first); must be picklable for ``jobs`` > 1
    prepare: Optional[Callable] = None
    data_file_mb: int = 100
    video_file_mb: int = 200
    chunks_size: int = 1000
    keep_staging: bool = False


# ── recordings ────────────────────────────────────────────────────────────────


@dataclass
class Recording:
    """A raw recording and the labels of its metadata.json (nothing decoded)."""

    path: Path
    episode_id: str
    task: str
    instruction: str
    station: Optional[str]
    status: str  # success | failure | pending | unknown
    meta: dict
    cameras: Dict[str, Path]
    has_control_source: bool = False

    @property
    def fps(self) -> int:
        """The cameras' frame rate (metadata.json ``camera_fps``; the stations record 30)."""
        return int(self.meta.get("camera_fps") or spec.FPS)

    @property
    def is_success(self) -> bool:
        return self.status == "success"


def recording_status(meta: dict) -> str:
    """success / failure from ``status``, else from a DAgger rollout's ``verdict``, else as is."""
    st = str(meta.get("status") or "unknown").strip().lower()
    if st not in ("success", "failure"):
        v = str(meta.get("verdict") or "").strip().lower()
        if v in ("success", "failure"):
            return v
    return st


def read_recording(path: Union[str, Path]) -> Recording:
    from raiden.s3_sync import recording_s3_name

    path = Path(path)
    mp = path / "metadata.json"
    meta = json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else {}
    task = meta.get("task_name") or path.parent.name
    cams = S.camera_files(path)
    if not cams:
        raise FileNotFoundError(f"{path}: no camera files in cameras/")
    has_cs = False
    rp = path / "robot_data.npz"
    if rp.exists():
        with np.load(rp, allow_pickle=False) as z:
            has_cs = "control_source" in z.files
    return Recording(
        path=path,
        episode_id=f"{task}__{recording_s3_name(path)}",
        task=task,
        instruction=meta.get("task_instruction") or task,
        station=meta.get("station_name"),
        status=recording_status(meta),
        meta=meta,
        cameras=cams,
        has_control_source=has_cs,
    )


def find_recordings(
    data_dir: Union[str, Path],
    tasks: Optional[Sequence[str]] = None,
    episodes: Optional[Sequence[str]] = None,
) -> List[Recording]:
    """The recordings of ``<data_dir>/raw/<task>/<rec>/`` (all tasks when ``tasks`` is None).

    ``episodes`` keeps only the named ones: recording folder names (``0007``), episode ids
    (``<Task>__<station>_<ts>``) or ``<task>/<folder>``.
    """
    base = Path(data_dir) / "raw"
    task_dirs = (
        [base / t for t in tasks]
        if tasks
        else sorted(d for d in base.iterdir() if d.is_dir())
    )
    recs: List[Recording] = []
    for td in task_dirs:
        if not td.is_dir():
            raise FileNotFoundError(f"no task directory {td}")
        for d in sorted(x for x in td.iterdir() if (x / "cameras").is_dir()):
            recs.append(read_recording(d))
    if episodes:
        want = set(episodes)
        recs = [
            r
            for r in recs
            if r.path.name in want
            or r.episode_id in want
            or f"{r.path.parent.name}/{r.path.name}" in want
        ]
        found = (
            {r.path.name for r in recs}
            | {r.episode_id for r in recs}
            | {f"{r.path.parent.name}/{r.path.name}" for r in recs}
        )
        missing = sorted(want - found)
        if missing:
            raise KeyError(f"no recordings named {missing[:5]}")
    return recs


# ── per-episode staging ───────────────────────────────────────────────────────


@dataclass
class StagedEpisode:
    """One converted recording, staged for the LeRobot writer (picklable)."""

    episode_id: str
    task: str
    instruction: str
    num_frames: int
    cameras: List[str]
    columns: Dict[str, np.ndarray]  # LeRobot data columns (no index columns)
    videos: Dict[str, Path]  # feature key -> staged mp4 (frame i = data row i)
    image_stats: Dict[str, dict]  # feature key -> LeRobot stats (3, 1, 1)
    record: dict  # meta/raiden/episodes.jsonl (episode_index / task_index added by the writer)
    columns_meta: Dict[str, object]  # Raiden's meta/episodes columns
    calibration: Optional[dict] = (
        None  # the normalized snapshot behind record["calib_id"]
    )
    robot_log: Optional[Path] = None
    frame_times: Optional[Path] = None
    staging: Optional[Path] = None
    seconds: float = 0.0


def image_key(cam: str) -> str:
    return f"observation.images.{cam}"


def right_eye_key(cam: str) -> str:
    """The right eye of a camera's rectified pair (``observation.images.<cam>_right_eye``)."""
    return f"observation.images.{cam}_right_eye"


def operator_id(name: Optional[str], salt: Optional[str]) -> Optional[str]:
    """Stable pseudonym ``op_<10 hex>``: HMAC-SHA256(salt, name)."""
    if not name:
        return None
    key = (salt if salt is not None else "raiden").encode()
    return (
        "op_" + hmac.new(key, name.strip().lower().encode(), "sha256").hexdigest()[:10]
    )


def _git_sha() -> Optional[str]:
    import subprocess

    try:
        root = Path(__file__).resolve().parents[2]
        out = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--short=12", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        return out.stdout.strip() or None
    except Exception:  # noqa: BLE001
        return None


def code_versions() -> dict:
    from importlib.metadata import PackageNotFoundError, version

    try:
        v = version("raiden")
    except PackageNotFoundError:
        v = None
    out = {"raiden": v, "git": _git_sha()}
    try:
        out.update(video.av_versions())
    except ImportError:
        pass
    sdk = S.installed_sdk_version()
    if sdk:
        out["zed_sdk"] = sdk
    return out


def _utc(ns: int) -> str:
    return (
        datetime.datetime.fromtimestamp(int(ns) / 1e9, tz=datetime.timezone.utc)
        .isoformat()
        .replace("+00:00", "Z")
    )


class _Lane:
    """One writer's frames, encoded in order on its own thread (PyAV releases the GIL), so
    decoding overlaps encoding; at most ``max_pending`` frames wait."""

    def __init__(self, max_pending: int = 8):
        self._pool = ThreadPoolExecutor(max_workers=1)
        self._pending: Deque[Future] = collections.deque()
        self._max = max_pending
        self.busy_s = 0.0

    def _timed(self, fn, *args) -> None:
        t0 = time.perf_counter()
        fn(*args)
        self.busy_s += time.perf_counter() - t0

    def __call__(self, fn, *args) -> None:
        self._pending.append(self._pool.submit(self._timed, fn, *args))
        while len(self._pending) > self._max:
            self._pending.popleft().result()

    def close(self, wait: bool = True) -> None:
        try:
            while wait and self._pending:
                self._pending.popleft().result()
            for f in self._pending:
                f.cancel()
        finally:
            self._pool.shutdown(wait=True)


def _runs(indices: List[int]) -> List[List[int]]:
    """[[frame, source frame, length], ...]: which source frames became which frames."""
    runs: List[List[int]] = []
    for i, s in enumerate(indices):
        if runs and runs[-1][0] + runs[-1][2] == i and runs[-1][1] + runs[-1][2] == s:
            runs[-1][2] += 1
        else:
            runs.append([i, int(s), 1])
    return runs


def pairing_id(source_sha256: str, decode: dict, runs: List[List[int]]) -> str:
    """Id of one decode (``sp_`` + 16 hex) the left and right eye of a camera share: the source
    file, the decode settings (SDK included) and which source frame became which frame."""
    key = {"source_sha256": source_sha256, "decode": decode, "runs": runs}
    blob = json.dumps(key, sort_keys=True, separators=(",", ":")).encode()
    return "sp_" + hashlib.sha256(blob).hexdigest()[:16]


def _prefetch(it: Iterator, depth: int = 4) -> Iterator:
    """Run an iterator on its own thread, ``depth`` items ahead: the cameras decode in parallel
    (the ZED SDK releases the GIL; 4 ZED stereo streams: ~29 ms per slot instead of ~80)."""
    import queue
    import threading

    q: "queue.Queue" = queue.Queue(maxsize=depth)
    done = object()
    err: List[BaseException] = []
    stop = threading.Event()

    def run() -> None:
        try:
            for x in it:
                while not stop.is_set():
                    try:
                        q.put(x, timeout=0.5)
                        break
                    except queue.Full:
                        continue
                if stop.is_set():
                    return
        except BaseException as e:  # noqa: BLE001 - re-raised in the consumer
            err.append(e)
        finally:
            q.put(done)

    t = threading.Thread(target=run, daemon=True)
    t.start()
    try:
        while True:
            x = q.get()
            if x is done:
                break
            yield x
        if err:
            raise err[0]
    finally:
        stop.set()  # the consumer stopped early: let the thread end
        while t.is_alive():
            try:
                q.get(timeout=0.1)
            except queue.Empty:
                pass
        t.join()


def _slots(
    streams: Dict[str, S.CameraStream],
    ref: str,
    offsets_ns: Dict[str, int],
    tolerance_ns: int,
    read: Optional[Dict[str, int]] = None,
) -> Iterator[Dict[str, tuple]]:
    """The frame grid: every frame of the reference camera, with each other camera's frame
    captured nearest to it. A slot is yielded when every camera has a frame within
    ``tolerance_ns`` of the reference (a camera that dropped the frame, has not started or has
    ended skips the slot) that no earlier slot used: ``{cam: (source index, capture ns, Frame)}``.

    The ZED cameras run free (each at its own phase), so the frames of one slot are up to half
    a frame apart; capture times below 2020 (hardware counters, not Unix ns) are compared
    relative to each camera's first frame instead. ``read``, if given, gets each camera's
    number of frames read, so a caller can name a camera that gave none.
    """
    its = {c: _prefetch(iter(s)) for c, s in streams.items()}
    try:
        count = {c: -1 for c in streams}

        def pull(c: str) -> Optional[tuple]:
            f = next(its[c], None)
            if f is None:
                return None
            count[c] += 1
            if read is not None:
                read[c] = count[c] + 1
            return (count[c], int(f.timestamp_ns) + offsets_ns.get(c, 0), f)

        others = [c for c in streams if c != ref]
        cur = {c: pull(c) for c in others}
        ahead = {c: pull(c) for c in others}
        first_ref = pull(ref)
        if first_ref is None or any(cur[c] is None for c in others):
            return
        wall = all(
            x[1] > _WALL_CLOCK_MIN_NS for x in [first_ref] + [cur[c] for c in others]
        )
        t0 = {c: cur[c][1] for c in others}
        t0[ref] = first_ref[1]

        def t(c: str, x: tuple) -> int:
            return x[1] if wall else x[1] - t0[c]

        last = {c: -1 for c in others}
        r = first_ref
        while r is not None:
            tr = t(ref, r)
            ok = True
            for c in others:
                while ahead[c] is not None and abs(t(c, ahead[c]) - tr) <= abs(
                    t(c, cur[c]) - tr
                ):
                    cur[c], ahead[c] = ahead[c], pull(c)
                if ahead[c] is None and t(c, cur[c]) < tr - tolerance_ns:
                    return  # this camera has ended: no later slot can have all cameras
                if abs(t(c, cur[c]) - tr) > tolerance_ns or cur[c][0] <= last[c]:
                    ok = False
            if ok:
                for c in others:
                    last[c] = cur[c][0]
                yield {ref: r, **{c: cur[c] for c in others}}
            r = pull(ref)
    finally:
        for g in its.values():  # stop the decode threads before the streams close
            g.close()


def _stats(x: np.ndarray) -> dict:
    """LeRobot's per-feature stats: min, max, mean, std, count and q01 .. q99."""
    x = np.asarray(x, dtype=np.float64)
    x = x[:, None] if x.ndim == 1 else x
    out = {
        "min": x.min(axis=0),
        "max": x.max(axis=0),
        "mean": x.mean(axis=0),
        "std": x.std(axis=0),
        "count": np.array([len(x)]),
    }
    for k, q in (
        ("q01", 0.01),
        ("q10", 0.10),
        ("q50", 0.50),
        ("q90", 0.90),
        ("q99", 0.99),
    ):
        out[k] = np.quantile(x, q, axis=0)
    return out


def _image_stats(samples: List[np.ndarray]) -> dict:
    """Pixel stats in [0, 1], shape (3, 1, 1), of the sampled frames (every 30th, 8x subsampled)."""
    s = _stats(np.concatenate(samples).astype(np.float64) / 255.0)
    out = {k: v.reshape(3, 1, 1) for k, v in s.items() if k != "count"}
    out["count"] = np.array([len(samples)])
    return out


def _write_robot_log(robot: Dict[str, np.ndarray], path: Path) -> None:
    import pyarrow.parquet as pq

    from raiden.dataset.frames import robot_to_arrow

    pq.write_table(robot_to_arrow(robot), path, compression="zstd")


def _write_frame_times(cols: Dict[str, np.ndarray], cameras: List[str], path: Path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    names = ["frame_index", "timestamp_ns", "sync_skew_ms"] + [
        f"ts_ns.{c}" for c in cameras
    ]
    t = pa.table({k: pa.array(np.asarray(cols[k])) for k in names})
    pq.write_table(t, path, compression="zstd")
    return names


def convert_recording(
    rec: Recording,
    staging: Union[str, Path],
    opts: ConvertOptions,
    cameras: List[str],
    dagger: bool,
    fps: Optional[int] = None,
    open_stream: Optional[Callable[[Path, str, bool], S.CameraStream]] = None,
    log=print,
) -> StagedEpisode:
    """Decode, encode and sample one recording into ``staging`` (see the module docstring).

    ``open_stream(path, camera, stereo)`` opens a camera file (default
    :func:`raiden.dataset.sources.open_stream`).
    """
    from raiden.dataset import frames as F

    open_stream = open_stream or S.open_stream
    fps = int(fps or rec.fps)
    tol_ms = opts.sync_tolerance_ms or 500.0 / fps
    t_start = time.time()
    staging = Path(staging)
    if staging.exists() and any(staging.iterdir()):
        raise FileExistsError(f"{staging} exists and is not empty")
    staging.mkdir(parents=True, exist_ok=True)
    raw = rec.path
    meta = rec.meta
    missing = [c for c in cameras if c not in rec.cameras]
    if missing:
        raise ValueError(f"{rec.episode_id}: no camera files for {missing}")
    rp = raw / "robot_data.npz"
    if not rp.exists():
        raise FileNotFoundError(f"{rp} missing")
    with np.load(rp, allow_pickle=False) as z:
        robot = {k: z[k] for k in z.files}
    t_robot = np.asarray(robot.get("timestamps"), dtype=np.int64)
    if robot.get("timestamps") is None or robot["timestamps"].dtype != np.int64:
        raise ValueError(
            f"{rp}: timestamps are not int64 Unix ns (a legacy recording): cannot be aligned "
            "with the cameras"
        )
    cp = raw / "calibration_results.json"
    calib_raw = json.loads(cp.read_text(encoding="utf-8")) if cp.exists() else None
    calib = geometry.normalize_calibration(calib_raw)
    cam_cfg = meta.get("camera_config") or {}
    roles = {c: geometry.camera_role(c, cam_cfg) for c in cameras}
    rs_offsets = {
        c: int(v)
        for c, v in (meta.get("realsense_clock_offsets") or {}).items()
        if c in cameras and rec.cameras[c].suffix == ".bag"
    }

    # source files: sha256 (cross-checked against the raw manifest when there is one)
    manifest = S.manifest_sha256(raw)
    raw_sha: Dict[str, str] = {}
    notes: List[str] = []
    for rel in ["metadata.json", "robot_data.npz", "calibration_results.json"] + [
        f"cameras/{rec.cameras[c].name}" for c in cameras
    ]:
        p = raw / rel
        if not p.exists():
            continue
        sha = S.sha256_file(p)
        raw_sha[rel] = sha
        want = (manifest or {}).get(rel)
        if want is not None and want != sha and rel != "metadata.json":
            raise ValueError(f"{p}: sha256 {sha[:12]} != raw manifest {want[:12]}")
    for c in cameras:
        if rec.cameras[c].suffix == ".svo2" and rec.cameras[c].is_file():
            S.check_svo_readable(rec.cameras[c])

    streams: Dict[str, S.CameraStream] = {}
    slots = None
    lanes: List[_Lane] = []
    writers: Dict[str, video.VideoWriter] = {}
    try:
        for c in cameras:
            streams[c] = open_stream(rec.cameras[c], c, opts.stereo)
        stereo_cams = [c for c in cameras if streams[c].stereo]
        K: Dict[str, dict] = {}
        flip = {c: c in geometry.FLIP_CAMERAS for c in cameras}
        for c in cameras:
            k = streams[c].intrinsics()
            W, H = int(k["width"]), int(k["height"])
            K[c] = (
                dmod.rotate_180_intrinsics(k, W, H)
                if flip[c]
                else {q: float(k[q]) for q in ("fx", "fy", "cx", "cy")}
            )
            K[c].update(width=W, height=H)
        preset = video.resolve_preset(opts.codec, opts.crf)
        keys: Dict[str, tuple] = {}  # feature key -> (camera, eye)
        for c in cameras:
            keys[image_key(c)] = (c, "left")
            if c in stereo_cams:
                keys[right_eye_key(c)] = (c, "right")
        lane = {}
        for key, (c, _) in keys.items():
            writers[key] = video.VideoWriter(
                staging / f"{key}.mp4",
                K[c]["width"],
                K[c]["height"],
                preset=preset,
                color=opts.color,
                fps=fps,
            )
            lane[key] = _Lane()
            lanes.append(lane[key])
        n_est = min([n for n in (s.num_frames() for s in streams.values()) if n] or [0])
        check_at = (
            set(np.unique(np.linspace(0, n_est - 1, CHECK_FRAMES).astype(int)).tolist())
            if n_est
            else set(range(0, 90 * CHECK_FRAMES, 90))
        )
        kept: Dict[str, Dict[int, np.ndarray]] = {k: {} for k in keys}
        samples: Dict[str, List[np.ndarray]] = {k: [] for k in keys}
        rgb_stats = {c: video.FrameStats() for c in cameras}
        cam_ts: Dict[str, List[int]] = {c: [] for c in cameras}
        src_idx: Dict[str, List[int]] = {c: [] for c in cameras}
        dropped = 0
        n = 0
        t_loop = time.time()
        ref = spec.REFERENCE_CAMERA if spec.REFERENCE_CAMERA in cameras else cameras[0]
        tol = int(round(tol_ms * 1e6))
        read: Dict[str, int] = {c: 0 for c in cameras}
        slots = _slots(streams, ref, rs_offsets, tol, read)
        for slot in slots:
            if not (t_robot[0] <= slot[ref][1] <= t_robot[-1]):
                dropped += 1
                continue
            for key, (c, eye) in keys.items():
                fr = slot[c][2]
                bgr = fr.left_bgr if eye == "left" else fr.right_bgr
                if bgr is None:
                    raise RuntimeError(f"{c}: the reader gave no {eye} eye")
                img = bgr[::-1, ::-1, ::-1] if flip[c] else bgr[:, :, ::-1]
                img = np.ascontiguousarray(img)
                if img.shape[:2] != (K[c]["height"], K[c]["width"]):
                    raise ValueError(
                        f"{c}: frame {img.shape[:2]} != {K[c]['height']}x{K[c]['width']}"
                    )
                if eye == "left":
                    rgb_stats[c].add_rgb(img)
                if n % fps == 0:
                    samples[key].append(img[::8, ::8].reshape(-1, 3))
                if n in check_at and dmod.textured(img):
                    kept[key][n] = img
                lane[key](writers[key].write_rgb, img)
            for c in cameras:
                src_idx[c].append(int(slot[c][0]))
                cam_ts[c].append(int(slot[c][1]))
            n += 1
        slots.close()
        loop_s = time.time() - t_loop
        for ln in lanes:
            ln.close()
        lanes = []
        busy = {key: round(lane[key].busy_s, 1) for key in lane}
        for w in writers.values():
            w.close()
        writers = {}
        decode_info = {c: streams[c].info() for c in cameras}
        calib_pair = {c: streams[c].stereo_calib() for c in stereo_cams}
    finally:
        if slots is not None:
            slots.close()  # the decode threads end before the streams close
        for ln in lanes:
            ln.close(wait=False)
        for w in writers.values():
            try:
                w._out.close()
            except Exception:  # noqa: BLE001
                pass
        for s in streams.values():
            s.close()
    if n < 2:
        # A camera that gave no frame at all is an unreadable file (e.g. a truncated svo2
        # whose index still reports frames, TRI-ML/raiden#8): name it.
        empty = [c for c in cameras if not read.get(c)]
        raise ValueError(
            f"{rec.episode_id}: {n} synchronized frame(s) inside the robot log"
            + (
                f"; no frame could be read from {', '.join(empty)} (unreadable file?)"
                if empty
                else ""
            )
        )
    if dropped:
        notes.append(f"{dropped} slot(s) outside the robot log dropped")

    # ── the encoded files against the eyes they were encoded from ───────────
    infos = {key: video.probe(staging / f"{key}.mp4") for key in keys}
    for key, inf in infos.items():
        if inf.num_frames != n:
            raise RuntimeError(f"{key}: {inf.num_frames} frames written, grid {n}")
    checks: Dict[str, Optional[dict]] = {}
    decoded: Dict[str, Dict[int, np.ndarray]] = {k: {} for k in keys}
    for key in keys:
        shifts = []
        with video.VideoReader(staging / f"{key}.mp4") as r:
            for i in sorted(kept[key]):
                img = r.get(i)
                decoded[key][i] = img
                shifts.append(dmod.image_shift(kept[key][i], img))
        checks[key] = dmod.summarize_shifts(
            shifts,
            "decoded file vs the eye it was encoded from, frame i: sub-pixel shift (x, y) "
            "(raiden.dataset.depth.image_shift) and luma PSNR",
        )
        if checks[key] and checks[key]["max_abs_shift_px"][1] >= spec.STEREO_MAX_DY_PX:
            raise RuntimeError(
                f"{key}: the encoded frames are {checks[key]['max_abs_shift_px']} px off the "
                f"decoded eye (> {spec.STEREO_MAX_DY_PX} px vertically)"
            )
    vdisp: Dict[str, dict] = {}
    for c in stereo_cams:
        lk, rk = image_key(c), right_eye_key(c)
        per = {
            i: dmod.vertical_disparity(decoded[lk][i], decoded[rk][i])
            for i in sorted(set(decoded[lk]) & set(decoded[rk]))
        }
        vdisp[c] = dmod.summarize_vertical_disparity(per)
        dy = vdisp[c]["dy_px"]
        if dy is not None and abs(dy) >= spec.STEREO_MAX_DY_PX:
            log(
                f"    WARNING {rec.episode_id} {c}: the pair is {dy:+.2f} px off vertically "
                f"(> {spec.STEREO_MAX_DY_PX} px): the ZED SDK's rectification of this camera; "
                "depth from it is degraded"
            )

    # ── vectors on the frame grid ─────────────────────────────────────────────
    grid = np.asarray(cam_ts[ref], dtype=np.int64)
    ok = {c: rgb_stats[c].ok() for c in cameras}
    table = F.build_frame_table(
        robot,
        grid,
        {c: np.asarray(cam_ts[c], dtype=np.int64) for c in cameras},
        cameras,
        roles,
        calib,
        command_interp=opts.command_interp,
        control=meta.get("control") or "leader",
        rgb_ok=ok,
    )
    tc = table.columns
    notes += table.notes
    cols: Dict[str, np.ndarray] = {
        "observation.state": tc["observation.joint_pos"].astype(np.float32),
        "action": tc["action.joint_cmd"].astype(np.float32),
        "observation.ee_pose": tc["observation.ee_pose"].astype(np.float32),
        "action.ee_pose": tc["action.ee_pose"].astype(np.float32),
    }
    for c in cameras:
        cols[f"observation.extrinsics.{c}"] = tc[f"extrinsics.{c}"].astype(np.float32)
    n_interv = None
    if dagger:
        if rec.has_control_source:
            cs = F.resample_flag_nearest(
                robot["control_source"],
                t_robot.astype(np.float64),
                grid.astype(np.float64),
            ).astype(np.int64)
        else:
            cs = np.zeros(n, dtype=np.int64)
        cols["control_source"] = cs
        cols["is_intervention"] = cs == 1
        n_interv = int((cs == 1).sum())
    cols["timestamp"] = (np.arange(n) / fps).astype(np.float32)
    cols["frame_index"] = np.arange(n, dtype=np.int64)

    robot_log = frame_times = None
    rl_rec = ft_rec = None
    if opts.robot_logs:
        robot_log = staging / "robot_log.parquet"
        _write_robot_log(robot, robot_log)
        frame_times = staging / "frame_times.parquet"
        ft_cols = _write_frame_times(tc, cameras, frame_times)
        ts_diff = np.diff(t_robot)
        rl_rec = {
            "rows": int(len(t_robot)),
            "hz": round(float(1e9 / np.median(ts_diff)), 2),
            "columns": ["timestamps"] + [k for k in robot if k != "timestamps"],
        }
        ft_rec = {"rows": n, "columns": ft_cols}

    # ── the episode's record (meta/raiden/episodes.jsonl) ───────────────────
    from raiden.dataset.extras import public_copy

    calib_pub = (
        public_copy(calib) if calib else None
    )  # what meta/raiden/calibration/ holds
    calib_id = geometry.calibration_id(calib_pub) if calib_pub else None
    salt = opts.operator_salt or os.environ.get("RAIDEN_DATASET_SALT")
    labels = dict((opts.labels or {}).get(rec.episode_id) or {})
    status = labels.pop("status", rec.status)
    skew = tc["sync_skew_ms"]
    ts_diff = np.diff(t_robot)
    cams_rec: Dict[str, dict] = {}
    stereo_cols: Dict[str, dict] = {}
    intr_cols: Dict[str, dict] = {}
    for c in cameras:
        src_rel = f"cameras/{rec.cameras[c].name}"
        runs = _runs(src_idx[c])
        pid = pairing_id(raw_sha.get(src_rel, ""), decode_info[c], runs)
        keys_c = {
            "rgb": image_key(c),
            "right_eye": right_eye_key(c) if c in stereo_cams else None,
            "extrinsics": f"observation.extrinsics.{c}",
        }
        k = {q: K[c][q] for q in ("fx", "fy", "cx", "cy")}
        intr_cols[c] = k
        rgb = {
            **video.preset_record(preset, opts.color),
            "source": {
                "kind": f"{streams[c].kind} recording: the "
                + (
                    "rectified left eye" if streams[c].kind == "zed" else "colour image"
                ),
                "file": src_rel,
                "sha256": raw_sha.get(src_rel),
                "svo_sdk_version": S.svo_sdk_version(rec.cameras[c])
                if rec.cameras[c].suffix == ".svo2" and rec.cameras[c].is_file()
                else None,
                "decode": decode_info[c],
                "frames": runs,
            },
            "pairing_id": pid,
            "check": checks[image_key(c)],
        }
        cr = {
            "keys": keys_c,
            "role": roles[c],
            "kind": streams[c].kind,
            "width": K[c]["width"],
            "height": K[c]["height"],
            "intrinsics": k,
            "rotated_180": flip[c],
            "serial": (cam_cfg.get(c) or {}).get("serial"),
            "extrinsics": table.extrinsics_source[c],
            "rgb": rgb,
            "rgb_flagged_frames": int((~ok[c]).sum()),
        }
        if c in stereo_cams:
            fx, baseline = calib_pair[c]
            sc = {
                "fx_px": float(fx),
                "baseline_m": float(baseline),
                "rotated_180": flip[c],
                "pairing_id": pid,
                "missing": [],
            }
            stereo_cols[c] = sc
            cr["stereo"] = {
                "eye": "right (rectified); the left eye is observation.images.<cam>",
                **sc,
                "right_eye_offset_m": [
                    (-1.0 if flip[c] else 1.0) * float(baseline),
                    0.0,
                    0.0,
                ],
                "vertical_disparity_px": vdisp[c]["dy_px"],
                "vertical_disparity": vdisp[c],
                "check": checks[right_eye_key(c)],
            }
        cams_rec[c] = cr
    gripper = meta.get("gripper")
    record = {
        "episode_id": rec.episode_id,
        "task": rec.task,
        "instruction": rec.instruction,
        "status": status,
        "is_success": status == "success",
        "station": rec.station,
        "control": meta.get("control"),
        "operator_id": operator_id(meta.get("teacher_name"), salt),
        "gripper": {
            # as recorded: finray / linear_4310, None in recordings from before it was recorded
            "recorded": gripper,
            "kinematics": "i2rt linear-4310 carriage (the FK model): the motor, stroke, "
            "command and EE site are the same for the finray and linear_4310 fingers",
            "value": "normalized, 0 = closed, 1 = open",
        },
        "start_time_utc": _utc(grid[0]),
        "num_frames": n,
        "fps": fps,
        "duration_s": round((int(grid[-1]) - int(grid[0])) / 1e9 + 1 / fps, 4),
        "robot_hz": round(float(1e9 / np.median(ts_diff)), 2) if len(ts_diff) else None,
        "reference_camera": ref,
        "calib_id": calib_id,
        "T_left_from_right": table.T_left_from_right.tolist()
        if table.T_left_from_right is not None
        else None,
        "cameras": cams_rec,
        "quality": {
            "max_sync_skew_ms": round(float(skew.max()), 3),
            "mean_sync_skew_ms": round(float(skew.mean()), 3),
            "sync_tolerance_ms": round(tol_ms, 3),
            "slots_outside_robot_log_dropped": dropped,
            "rgb_check": "black or flat frame (mean luma < 12 or std < 1.5 on an 8x subsample)",
        },
        "conventions": {
            "world_frame": spec.WORLD_FRAME,
            "ee_site": spec.EE_SITE,
            "fk_model": spec.FK_MODEL,
            "command_interp": opts.command_interp,
            "gripper": "normalized, 0 = closed, 1 = open",
            "wrist_extrinsics_time": "camera capture time",
        },
        "dagger": (
            {
                "episode_kind": meta.get("episode_kind"),
                "intervention_ratio": meta.get("intervention_ratio"),
                "intervention_frames": n_interv,
                "has_control_source": rec.has_control_source,
            }
            if dagger
            else None
        ),
        "provenance": {
            "source_format": "raiden raw recording (rd record)",
            "raw_sha256": raw_sha,
            "manifest": "raw manifest.json sha256 cross-checked"
            if manifest is not None
            else "no raw manifest.json",
            "code": code_versions(),
            "created_at": datetime.datetime.now(datetime.timezone.utc)
            .replace(microsecond=0)
            .isoformat()
            .replace("+00:00", "Z"),
            "timing": {"decode_encode_s": round(loop_s, 1), "encode_busy_s": busy},
            "notes": notes,
        },
        "source": {
            "recording": f"{rec.task}/{rec.episode_id.split('__', 1)[1]}",
            "sha256": raw_sha,
        },
        "robot_log": rl_rec,
        "frame_times": ft_rec,
        **labels,
    }
    cmeta: Dict[str, object] = {
        "episode_id": rec.episode_id,
        "raiden/task": rec.task,
        "raiden/is_success": status == "success",
        "raiden/station": rec.station,
        "raiden/control": meta.get("control"),
        "raiden/operator_id": record["operator_id"],
        "raiden/intrinsics": json.dumps(intr_cols),
    }
    if stereo_cams:
        cmeta["raiden/stereo"] = json.dumps(stereo_cols)
    if "split" in labels:
        cmeta["raiden/split"] = labels["split"]
    return StagedEpisode(
        episode_id=rec.episode_id,
        task=rec.task,
        instruction=rec.instruction,
        num_frames=n,
        cameras=list(cameras),
        columns=cols,
        videos={key: staging / f"{key}.mp4" for key in keys},
        image_stats={key: _image_stats(samples[key]) for key in keys},
        record=record,
        columns_meta=cmeta,
        calibration=calib_pub,
        robot_log=robot_log,
        frame_times=frame_times,
        staging=staging,
        seconds=round(time.time() - t_start, 1),
    )


# ── the dataset ───────────────────────────────────────────────────────────────


@dataclass
class ConvertResult:
    out: Path
    info: dict
    episodes: List[str]
    failed: Dict[str, str]
    seconds: Dict[str, float]
    report: Optional[object] = None  # raiden.dataset.check.Report

    @property
    def ok(self) -> bool:
        return not self.failed and (self.report is None or self.report.ok)


def plan_cameras(
    recordings: List[Recording], cameras: Optional[List[str]]
) -> List[str]:
    cams = spec.sort_cameras(cameras or list(recordings[0].cameras))
    bad = {
        r.episode_id: [c for c in cams if c not in r.cameras]
        for r in recordings
        if any(c not in r.cameras for c in cams)
    }
    if bad:
        eid, miss = next(iter(bad.items()))
        raise ValueError(
            f"{len(bad)} recording(s) lack camera(s) of the dataset, e.g. {eid}: {miss} "
            "(--cameras picks a common subset)"
        )
    kinds = {c: {r.cameras[c].suffix for r in recordings} for c in cams}
    mixed = {c: sorted(k) for c, k in kinds.items() if len(k) > 1}
    if mixed:
        raise ValueError(f"cameras recorded in different formats: {mixed}")
    return cams


def _job(rec, staging, opts, cameras, dagger, fps, open_stream=None, log=print):
    import contextlib

    try:
        with opts.prepare(rec) if opts.prepare else contextlib.nullcontext():
            staged = convert_recording(
                rec, staging, opts, cameras, dagger, fps, open_stream, log
            )
        return staged, None
    except Exception as e:  # noqa: BLE001 - reported per episode
        shutil.rmtree(staging, ignore_errors=True)
        return None, f"{type(e).__name__}: {e}"


def convert(
    recordings: List[Recording],
    out: Union[str, Path],
    opts: Optional[ConvertOptions] = None,
    log=print,
    open_stream: Optional[Callable[[Path, str, bool], S.CameraStream]] = None,
) -> ConvertResult:
    """Write the LeRobot dataset ``out`` from ``recordings`` (in this order; see the module doc)."""
    from raiden.dataset.lerobot import LeRobotWriter

    opts = opts or ConvertOptions()
    if opts.format not in FORMATS:
        raise ValueError(f"format must be one of {FORMATS}")
    if opts.color not in spec.COLORS:
        raise ValueError(f"color must be one of {spec.COLORS}")
    if not opts.include_failures:
        skipped = [r for r in recordings if not r.is_success]
        recordings = [r for r in recordings if r.is_success]
        if skipped:
            log(
                f"  {len(skipped)} recording(s) not labelled success skipped "
                "(--include-failures converts them too)"
            )
    if not recordings:
        raise ValueError("no recordings to convert")
    ids = [r.episode_id for r in recordings]
    for eid in ids:
        spec.split_episode_id(eid)
    if len(set(ids)) != len(ids):
        dup = sorted({i for i in ids if ids.count(i) > 1})
        raise ValueError(f"recordings with the same episode id: {dup[:3]}")
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} exists and is not empty")
    cameras = plan_cameras(recordings, opts.cameras)
    rates = sorted({r.fps for r in recordings})
    if len(rates) > 1:
        raise ValueError(
            f"recordings at different frame rates {rates}: LeRobot has one fps per dataset"
        )
    fps = rates[0]
    dagger = any(r.has_control_source for r in recordings)
    stage_root = out / STAGING_DIR
    # Only this conversion may own the tree removed in the finally block.
    stage_root.mkdir(parents=True)
    writer = LeRobotWriter(out, opts, cameras, dagger, fps=fps, log=log)
    failed: Dict[str, str] = {}
    seconds: Dict[str, float] = {}
    done: List[str] = []
    jobs = max(1, int(opts.jobs))
    log(
        f"Converting {len(recordings)} recording(s) -> {out} (LeRobot {opts.format}, "
        f"{', '.join(cameras)}, {jobs} process(es))"
    )

    def take(rec: Recording, staged: Optional[StagedEpisode], err: Optional[str]):
        if err is not None:
            failed[rec.episode_id] = err
            log(f"  FAIL {rec.episode_id}: {err}")
            return
        try:
            # A failed write may already have appended rows or video parts. Never
            # reuse that episode index or finalize a partially updated writer.
            k = writer.add(staged)
        finally:
            if not opts.keep_staging and staged.staging is not None:
                shutil.rmtree(staged.staging, ignore_errors=True)
        done.append(rec.episode_id)
        seconds[rec.episode_id] = staged.seconds
        log(
            f"  ok   {k:5d} {rec.episode_id}: {staged.num_frames} frames "
            f"({staged.seconds:.0f} s)"
        )

    try:
        if jobs == 1:
            for rec in recordings:
                stage = stage_root / rec.episode_id
                take(
                    rec, *_job(rec, stage, opts, cameras, dagger, fps, open_stream, log)
                )
        else:
            # results are added in order; at most 2 x jobs recordings are staged at a time.
            # spawn, not fork: this process has threads (decoders, encoders) whose locks a
            # forked child would inherit, and each worker opens its own ZED SDK / CUDA
            import multiprocessing

            ctx = multiprocessing.get_context("spawn")
            with ProcessPoolExecutor(max_workers=jobs, mp_context=ctx) as pool:
                pending: Deque[tuple] = collections.deque()
                it = iter(recordings)
                for rec in it:
                    pending.append(
                        (
                            rec,
                            pool.submit(
                                _job,
                                rec,
                                stage_root / rec.episode_id,
                                opts,
                                cameras,
                                dagger,
                                fps,
                                open_stream,
                            ),
                        )
                    )
                    if len(pending) >= 2 * jobs:
                        r0, f0 = pending.popleft()
                        take(r0, *f0.result())
                while pending:
                    r0, f0 = pending.popleft()
                    take(r0, *f0.result())
        if not done:
            raise RuntimeError(f"no episode converted ({len(failed)} failed)")
        info = writer.finish()
    finally:
        if not opts.keep_staging:
            shutil.rmtree(stage_root, ignore_errors=True)
    report = None
    if opts.check:
        from raiden.dataset.check import check_lerobot

        report = check_lerobot(out, public=True, forbid=list(opts.forbid))
    return ConvertResult(out, info, done, failed, seconds, report)


__all__ = [
    "ConvertOptions",
    "ConvertResult",
    "Recording",
    "StagedEpisode",
    "convert",
    "convert_recording",
    "find_recordings",
    "image_key",
    "operator_id",
    "read_recording",
    "right_eye_key",
]
