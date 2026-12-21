"""The check ``rd convert`` runs at the end: a LeRobot repo (v3.0 or v2.1) with Raiden's extras.

It checks, without lerobot installed:

- **meta/info.json**: ``codebase_version`` v3.0 or v2.1, fps, totals against the episodes and the
  data, no keys LeRobot does not know (lerobot 0.7 warns about them).
- **Every episode**: episodes 0..E-1; its data rows (episode_index, frame_index 0..n-1,
  timestamp = frame_index / fps, index, task_index); every video key's segment (v3.0) or file
  (v2.1) has exactly ``length`` frames at 1/fps, and its first and last frames decode
  (``decode=False`` skips the decoding); size and codec as in info.json; state and action finite.
- **Colour**: every video stream tagged BT.601 (``raiden.dataset.spec.COLOR``); other tags are
  warnings, errors with ``public=True``.
- **Recording ids**: ``episode_id`` on every row, unique, and the same order in
  meta/raiden/episodes.jsonl.
- **Stereo pairs**: every ``<cam>_right_eye`` key has its ``<cam>`` key with the same size, codec and
  fps, and per episode fx, baseline and the pairing id (both eyes from one decode).
- **Extrinsics**: wrist cameras never identity and moving; all poses rigid.
- **Extras**: meta/raiden files present and their sha256 as listed, calibration ids, robot model,
  robot logs (if written), stats for every feature.
- **Privacy**: no ``internal`` / operator-name keys, S3 URIs or home/temp paths in meta/ or the
  card, operator ids pseudonyms, none of the ``forbid`` strings (e.g. the operators' names)
  anywhere in meta/ or the card. Errors with ``public=True``, warnings otherwise.
- **Card**: README.md with a YAML header (robotics, LeRobot tag); the TODO licence is a warning.

``lerobot=True`` also loads the dataset with the installed ``lerobot`` (``LeRobotDataset``) and reads
the first and last frame of every episode through it.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Union

import numpy as np

from raiden.dataset import extras as X
from raiden.dataset import spec


@dataclass
class Report:
    target: str
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    checked: int = 0

    def err(self, msg: str) -> None:
        self.errors.append(f"{self.target}: {msg}")

    def warn(self, msg: str) -> None:
        self.warnings.append(f"{self.target}: {msg}")

    @property
    def ok(self) -> bool:
        return not self.errors


def format_report(rep: Report, max_lines: int = 200) -> str:
    lines = [
        f"checked {rep.checked} episode(s): {len(rep.errors)} error(s), "
        f"{len(rep.warnings)} warning(s)"
    ]
    for e in rep.errors[:max_lines]:
        lines.append(f"  ERROR  {e}")
    for w in rep.warnings[:max_lines]:
        lines.append(f"  warn   {w}")
    lines.append("PASS" if rep.ok else "FAIL")
    return "\n".join(lines)


#: info.json keys LeRobot v3.0 writes (anything else: lerobot 0.7 warns)
LEROBOT_INFO_KEYS = {
    "codebase_version",
    "robot_type",
    "total_episodes",
    "total_frames",
    "total_tasks",
    "chunks_size",
    "data_files_size_in_mb",
    "video_files_size_in_mb",
    "fps",
    "splits",
    "data_path",
    "video_path",
    "features",
    "storage_format",  # lerobot 0.7 (optional)
    "tools",  # lerobot 0.7 (optional)
}
_EPISODE_ID = re.compile(
    r"^[A-Za-z0-9_-]+__([A-Za-z0-9._-]+_)?\d{4}-\d{2}-\d{2}T\d{2}-\d{2}-\d{2}(\.\d+)?$"
)
#: colorspace names (raiden.dataset.video.probe) with the BT.601 matrix: SMPTE 170M, BT.470BG
_BT601 = {"bt601", "bt470bg"}
_OPERATOR_ID = re.compile(r"^op_[0-9a-f]{10}$")
_TS_TOL = 1e-4  # lerobot's timestamp tolerance (s)


def _walk(obj, path=""):
    """(path, key, value) of every dict item and list element."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            p = f"{path}.{k}" if path else str(k)
            yield p, k, v
            yield from _walk(v, p)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield f"{path}[{i}]", None, v
            yield from _walk(v, f"{path}[{i}]")


def _parquet_rows(p: Path) -> List[dict]:
    import pyarrow.parquet as pq

    return pq.read_table(p).to_pylist()


def _text_files(d: Path) -> Iterable[Path]:
    if (d / "README.md").exists():
        yield d / "README.md"
    for p in sorted((d / "meta").rglob("*")):
        if p.is_file() and p.suffix.lower() in (
            ".json",
            ".jsonl",
            ".xml",
            ".md",
            ".txt",
            ".yaml",
        ):
            yield p


def _check_privacy(d: Path, rep: Report, public: bool, forbid: Sequence[str]) -> None:
    flag = rep.err if public else rep.warn
    needles = [s.strip().lower() for s in forbid if s and s.strip()]
    for p in _text_files(d):
        rel = p.relative_to(d).as_posix()
        text = p.read_text(encoding="utf-8", errors="replace")
        hits = X.leaks(text)
        if hits:
            flag(f"{rel}: internal locations ({', '.join(sorted(set(hits))[:3])})")
        low = text.lower()
        for s in needles:
            if re.search(rf"(?<![a-z0-9]){re.escape(s)}(?![a-z0-9])", low):
                flag(f"{rel}: contains a forbidden string ({s[:2]}…)")
        if p.suffix in (".json", ".jsonl"):
            objs = (
                [json.loads(x) for x in text.splitlines() if x.strip()]
                if p.suffix == ".jsonl"
                else [json.loads(text)]
            )
            for obj in objs:
                for path, key, v in _walk(obj):
                    if key in X.PRIVATE_KEYS:
                        flag(f"{rel}: key {path} (names or internal fields)")
                    if (
                        key == "operator_id"
                        and v is not None
                        and not _OPERATOR_ID.match(str(v))
                    ):
                        flag(f"{rel}: {path} is not a pseudonym (op_ + 10 hex)")
    for p in sorted((d / "meta").rglob("*.parquet")):
        rel = p.relative_to(d).as_posix()
        for i, row in enumerate(_parquet_rows(p)):
            for path, key, v in _walk(row):
                if key in X.PRIVATE_KEYS:
                    flag(f"{rel}: column {path}")
                if isinstance(v, str):
                    if X.leaks(v):
                        flag(f"{rel} row {i}: {path} has an internal location")
                    lv = v.lower()
                    for s in needles:
                        if re.search(rf"(?<![a-z0-9]){re.escape(s)}(?![a-z0-9])", lv):
                            flag(f"{rel} row {i}: {path} contains a forbidden string")
            op = row.get("raiden/operator_id")
            if op is not None and not _OPERATOR_ID.match(str(op)):
                flag(f"{rel} row {i}: raiden/operator_id is not a pseudonym")


def _check_card(d: Path, rep: Report, info: dict) -> None:
    from raiden.dataset.card import LICENSE_TODO, front_matter

    p = d / "README.md"
    if not p.exists():
        rep.err("no README.md (dataset card): raiden.dataset.card.write_card(<dir>)")
        return
    text = p.read_text(encoding="utf-8")
    try:
        fm = front_matter(text)
    except Exception as e:  # noqa: BLE001 - yaml errors
        rep.err(f"README.md: YAML header does not parse: {e}")
        return
    if fm is None:
        rep.err("README.md: no YAML header")
        return
    if "robotics" not in (fm.get("task_categories") or []):
        rep.err("README.md: task_categories lacks robotics")
    if "LeRobot" not in (fm.get("tags") or []):
        rep.err("README.md: tags lack LeRobot")
    if info.get("codebase_version") and info["codebase_version"] not in text:
        rep.err(f"README.md does not state codebase_version {info['codebase_version']}")
    if (
        fm.get("license") in (None, "", "TODO")
        or fm.get("license_name") == LICENSE_TODO
    ):
        rep.warn("README.md: the licence is a TODO placeholder (not decided)")
    if "TODO" in text.split("## Citation", 1)[-1]:
        rep.warn("README.md: the citation is a TODO placeholder")
    if "<org>/<repo>" in text:
        rep.warn("README.md: no repo id (raiden.dataset.card.write_card(repo_id=...))")


def _rigid(T: np.ndarray, tol: float = 1e-3) -> np.ndarray:
    T = T.reshape(-1, 4, 4).astype(np.float64)
    R = T[:, :3, :3]
    ortho = np.abs(np.einsum("nij,nkj->nik", R, R) - np.eye(3)).max(axis=(1, 2)) < tol
    det = np.abs(np.linalg.det(R) - 1) < tol
    last = np.abs(T[:, 3] - np.array([0, 0, 0, 1.0])).max(axis=1) < 1e-6
    return ortho & det & last


def _colour(rep: Report, keys_bad: List[str], public: bool) -> None:
    if keys_bad:
        (rep.err if public else rep.warn)(
            f"{len(keys_bad)} video key(s) are not BT.601-tagged (e.g. {keys_bad[0]}): decoders "
            "that ignore the tag (PyAV 15, OpenCV) decode them with the BT.601 matrix, others "
            "with the tagged one, so the colours depend on the decoder"
        )


def _frames_at(t: np.ndarray, a: float, n: int, fps: float) -> bool:
    return abs(t[0] - a) <= _TS_TOL and (
        np.abs(np.diff(t) - 1.0 / fps).max(initial=0) <= _TS_TOL
    )


def _decode_ends(rep: Report, p: Path, s0: int, s1: int, h: int, w: int, what: str):
    from raiden.dataset import video

    with video.VideoReader(p) as r:
        for i in (s0, s1):
            try:
                img = r.get(i)
            except Exception as ex:  # noqa: BLE001
                rep.err(f"{what} frame {i - s0}: {ex}")
                return
            if img.shape[0] != h or img.shape[1] != w:
                rep.err(f"{what} decodes {img.shape}")


def _video_segments(
    rep: Report, d: Path, info: dict, eps: List[dict], decode: bool, public: bool
) -> None:
    """v3.0: each episode's segment of the concatenated files."""
    from raiden.dataset import video

    fps = float(info["fps"])
    vkeys = [k for k, f in info["features"].items() if f["dtype"] == "video"]
    tmpl = info["video_path"]
    bad_colour: List[str] = []
    for key in vkeys:
        ft = info["features"][key]
        by_file: Dict[tuple, List[dict]] = {}
        for e in eps:
            ci, fi = (
                e.get(f"videos/{key}/chunk_index"),
                e.get(f"videos/{key}/file_index"),
            )
            if ci is None or fi is None:
                rep.err(f"episode {e['episode_index']}: no {key} file index")
                continue
            by_file.setdefault((int(ci), int(fi)), []).append(e)
        for (ci, fi), es in sorted(by_file.items()):
            p = d / tmpl.format(video_key=key, chunk_index=ci, file_index=fi)
            if not p.exists():
                rep.err(f"{key}: {p.relative_to(d)} missing")
                continue
            vi = video.probe(p)
            if vi.colorspace not in _BT601 and key not in bad_colour:
                bad_colour.append(key)
            t = vi.pts.astype(np.float64) * float(vi.time_base)
            h, w = ft["shape"][0], ft["shape"][1]
            if (vi.height, vi.width) != (h, w):
                rep.err(
                    f"{p.relative_to(d)}: {vi.width}x{vi.height}, info.json {w}x{h}"
                )
            want = (ft.get("info") or {}).get("video.codec")
            if want and vi.codec != want:
                rep.err(f"{p.relative_to(d)}: codec {vi.codec}, info.json {want}")
            if vi.has_b_frames:
                rep.err(f"{p.relative_to(d)}: B-frames (pts != dts)")
            spans = []
            for e in es:
                a = float(e[f"videos/{key}/from_timestamp"])
                b = float(e[f"videos/{key}/to_timestamp"])
                n = int(e["length"])
                sel = np.flatnonzero((t >= a - _TS_TOL) & (t < b - _TS_TOL))
                if len(sel) != n:
                    rep.err(
                        f"episode {e['episode_index']} ({e.get('episode_id')}): {key} has "
                        f"{len(sel)} frames in [{a:.4f}, {b:.4f}), length {n}"
                    )
                    continue
                if not _frames_at(t[sel], a, n, fps):
                    rep.err(
                        f"episode {e['episode_index']}: {key} pts are not {fps:g} fps from {a}"
                    )
                spans.append((int(sel[0]), int(sel[-1]), e))
            covered = sum(s1 - s0 + 1 for s0, s1, _ in spans)
            if covered != len(t) and len(spans) == len(es):
                rep.warn(
                    f"{p.relative_to(d)}: {len(t) - covered} frame(s) outside every episode"
                )
            if decode:
                for s0, s1, e in spans:
                    _decode_ends(
                        rep, p, s0, s1, h, w, f"episode {e['episode_index']}: {key}"
                    )
    _colour(rep, bad_colour, public)


def _video_files_v21(
    rep: Report, d: Path, info: dict, eps: List[dict], decode: bool, public: bool
) -> None:
    """v2.1: one file per episode and key."""
    from raiden.dataset import video

    fps = float(info["fps"])
    cs = int(info.get("chunks_size") or 1000)
    vkeys = [k for k, f in info["features"].items() if f["dtype"] == "video"]
    bad_colour: List[str] = []
    for key in vkeys:
        ft = info["features"][key]
        h, w = ft["shape"][0], ft["shape"][1]
        for e in eps:
            k = int(e["episode_index"])
            p = d / info["video_path"].format(
                episode_chunk=k // cs, video_key=key, episode_index=k
            )
            if not p.exists():
                rep.err(f"episode {k}: {p.relative_to(d)} missing")
                continue
            vi = video.probe(p)
            if vi.colorspace not in _BT601 and key not in bad_colour:
                bad_colour.append(key)
            if (vi.height, vi.width) != (h, w):
                rep.err(
                    f"{p.relative_to(d)}: {vi.width}x{vi.height}, info.json {w}x{h}"
                )
            want = (ft.get("info") or {}).get("video.codec")
            if want and vi.codec != want:
                rep.err(f"{p.relative_to(d)}: codec {vi.codec}, info.json {want}")
            if vi.has_b_frames:
                rep.err(f"{p.relative_to(d)}: B-frames (pts != dts)")
            n = int(e["length"])
            t = vi.pts.astype(np.float64) * float(vi.time_base)
            if len(t) != n:
                rep.err(f"episode {k}: {key} has {len(t)} frames, length {n}")
                continue
            if not _frames_at(t, 0.0, n, fps):
                rep.err(f"episode {k}: {key} pts are not {fps:g} fps from 0")
            if decode:
                _decode_ends(rep, p, 0, n - 1, h, w, f"episode {k}: {key}")
    _colour(rep, bad_colour, public)


def _check_rows(rep: Report, rel: str, t, info: dict, es: List[dict], start: int):
    """The data rows of the episodes ``es`` in table ``t`` (``start``: the table's first index)."""
    from raiden.dataset.frames import table_to_numpy

    fps = float(info["fps"])
    col = {
        k: table_to_numpy(t, k)
        for k in ("index", "episode_index", "frame_index", "timestamp", "task_index")
    }
    for e in es:
        k = int(e["episode_index"])
        a = int(e.get("dataset_from_index", start)) - start
        n = int(e["length"])
        b = a + n
        if n <= 0 or a < 0 or b > t.num_rows:
            rep.err(f"episode {k}: rows [{a}, {b}) not in {rel} ({t.num_rows} rows)")
            continue
        sl = slice(a, b)
        if not (col["episode_index"][sl] == k).all():
            rep.err(f"episode {k}: data rows with another episode_index")
        if not np.array_equal(col["frame_index"][sl], np.arange(n)):
            rep.err(f"episode {k}: frame_index is not 0..{n - 1}")
        if not np.allclose(
            col["timestamp"][sl], np.arange(n) / fps, atol=_TS_TOL, rtol=0
        ):
            rep.err(f"episode {k}: timestamp != frame_index / {fps:g}")
        if not np.array_equal(col["index"][sl], np.arange(start + a, start + b)):
            rep.err(f"episode {k}: index is not contiguous")
        if len(np.unique(col["task_index"][sl])) != 1:
            rep.err(f"episode {k}: several task_index values")


def _check_values(rep: Report, rel: str, t, info: dict, es, start, cams_wrist):
    from raiden.dataset.frames import table_to_numpy

    feats = info["features"]
    for key in ("observation.state", "action", "observation.ee_pose", "action.ee_pose"):
        if key in feats and not np.isfinite(table_to_numpy(t, key)).all():
            rep.err(f"{rel}: {key} has NaN / inf")
    for key in [k for k in feats if k.startswith("observation.extrinsics.")]:
        T = table_to_numpy(t, key).reshape(-1, 16)
        fin = np.isfinite(T).all(axis=1)
        if not fin.all():
            rep.warn(
                f"{rel}: {key} is NaN on {int((~fin).sum())} frame(s) (no calibration for "
                "the camera)"
            )
        T = T[fin]
        if not len(T):
            continue
        if not _rigid(T).all():
            rep.err(f"{rel}: {key} has non-rigid poses")
        cam = key.split("observation.extrinsics.", 1)[1]
        if cam not in cams_wrist:
            continue
        ident = np.all(np.abs(T - np.eye(4).reshape(16)) < 1e-6, axis=1)
        if ident.any():
            rep.err(f"{rel}: {key} is identity on {int(ident.sum())} frame(s)")
        T_all = table_to_numpy(t, key).reshape(-1, 16)
        for e in es:
            a = int(e.get("dataset_from_index", start)) - start
            seg = T_all[a : a + int(e["length"])]
            seg = seg[np.isfinite(seg).all(axis=1)]
            if len(seg) > 1 and np.ptp(seg[:, [3, 7, 11]], axis=0).max() < 1e-3:
                rep.warn(f"episode {e['episode_index']}: {key} does not move (< 1 mm)")


def _check_data(
    rep: Report, d: Path, info: dict, eps: List[dict], cams_wrist: List[str]
) -> None:
    import pyarrow.parquet as pq

    feats = info["features"]
    groups: Dict[Path, List[dict]] = {}
    if info["codebase_version"] == "v3.0":
        for e in eps:
            p = d / info["data_path"].format(
                chunk_index=int(e["data/chunk_index"]),
                file_index=int(e["data/file_index"]),
            )
            groups.setdefault(p, []).append(e)
    else:
        cs = int(info.get("chunks_size") or 1000)
        for e in eps:
            k = int(e["episode_index"])
            p = d / info["data_path"].format(episode_chunk=k // cs, episode_index=k)
            groups.setdefault(p, []).append(e)
    n_rows = 0
    pos = 0
    for p, es in groups.items():
        rel = p.relative_to(d).as_posix()
        if not p.exists():
            rep.err(f"{rel} missing")
            continue
        t = pq.read_table(p)
        n_rows += t.num_rows
        missing = [
            k
            for k, f in feats.items()
            if f["dtype"] != "video" and k not in t.column_names
        ]
        if missing:
            rep.err(f"{rel}: no columns {missing[:4]}")
            continue
        from raiden.dataset.frames import table_to_numpy

        start = int(table_to_numpy(t, "index")[0]) if t.num_rows else 0
        if start != pos:
            rep.err(f"{rel}: index starts at {start}, expected {pos}")
        pos += t.num_rows
        _check_rows(rep, rel, t, info, es, start)
        _check_values(rep, rel, t, info, es, start, cams_wrist)
    if n_rows != int(info["total_frames"]):
        rep.err(
            f"data has {n_rows} rows, info.json total_frames {info['total_frames']}"
        )


def _check_extras(rep: Report, d: Path, info: dict, eps: List[dict]) -> dict:
    sha256_file = X.sha256_file

    p = d / X.INFO_JSON
    if not p.exists():
        rep.err(f"no {X.INFO_JSON} (Raiden's extras)")
        return {}
    rinfo = json.loads(p.read_text(encoding="utf-8"))
    if rinfo.get("extension") != X.EXTENSION:
        rep.err(f"{X.INFO_JSON}: extension {rinfo.get('extension')!r}")
    for rel, sha in (rinfo.get("sha256") or {}).items():
        f = d / rel
        if not f.exists():
            rep.err(f"{rel} missing (listed in {X.INFO_JSON})")
        elif sha256_file(f) != sha:
            rep.err(f"{rel}: sha256 differs from {X.INFO_JSON}")
    listed = set(rinfo.get("sha256") or {})
    for base in (d / X.META_DIR, d / "raiden"):
        for f in sorted(base.rglob("*")) if base.exists() else []:
            rel = f.relative_to(d).as_posix()
            if f.is_file() and rel != X.INFO_JSON and rel not in listed:
                rep.warn(f"{rel}: not listed in {X.INFO_JSON} sha256")
    try:
        recs = X.read_records(d)
    except FileNotFoundError:
        rep.err(f"no {X.EPISODES_JSONL}")
        return rinfo
    if [r.get("episode_id") for r in recs] != [e.get("episode_id") for e in eps]:
        rep.err(
            f"{X.EPISODES_JSONL}: episode ids differ from meta/episodes (order or set)"
        )
    if [r.get("episode_index") for r in recs] != [e["episode_index"] for e in eps]:
        rep.err(f"{X.EPISODES_JSONL}: episode_index differs from meta/episodes")
    tp = d / X.TASKS_JSON
    tasks = json.loads(tp.read_text(encoding="utf-8")) if tp.exists() else None
    if tasks is None:
        rep.err(f"no {X.TASKS_JSON}")
    for r in recs:
        eid = r.get("episode_id")
        cid = r.get("calib_id")
        if cid and not (d / X.CALIBRATION_DIR / f"{cid}.json").exists():
            rep.err(f"{eid}: {X.CALIBRATION_DIR}/{cid}.json missing")
        if not cid:
            rep.warn(f"{eid}: no calib_id")
        if not (r.get("source") or {}).get("sha256"):
            rep.err(f"{eid}: no source sha256")
        if tasks is not None and r.get("task_index") not in {
            t["task_index"] for t in tasks
        }:
            rep.err(f"{eid}: task_index {r.get('task_index')} not in {X.TASKS_JSON}")
        if (rinfo.get("export") or {}).get("robot_logs"):
            _check_robot_log(rep, d, r)
    robot = d / X.ROBOT_DIR / "robot.json"
    if not robot.exists():
        rep.err(f"no {X.ROBOT_DIR}/robot.json")
    else:
        rj = json.loads(robot.read_text(encoding="utf-8"))
        mj = d / X.ROBOT_DIR / rj.get("mjcf", "")
        if not mj.is_file() or sha256_file(mj) != rj.get("mjcf_sha256"):
            rep.err(
                f"{X.ROBOT_DIR}: MJCF missing or its sha256 differs from robot.json"
            )
        for name, sha in (
            (rj.get("meshes") or {}).items()
            if isinstance(rj.get("meshes"), dict)
            else []
        ):
            m = d / X.ROBOT_DIR / "meshes" / name
            if not m.exists() or sha256_file(m) != sha:
                rep.err(f"{X.ROBOT_DIR}/meshes/{name} missing or changed")
    rinfo["_records"] = recs
    return rinfo


def _check_robot_log(rep: Report, d: Path, r: dict) -> None:
    import pyarrow.parquet as pq

    eid = r.get("episode_id")
    rl, ft = r.get("robot_log"), r.get("frame_times")
    if not ft or not (d / ft["path"]).exists():
        rep.err(f"{eid}: no frame times ({X.FRAME_TIMES_DIR})")
        return
    fts = pq.read_table(d / ft["path"], columns=["timestamp_ns"]).column(0).to_numpy()
    if len(fts) != int(r["num_frames"]) or not (np.diff(fts) > 0).all():
        rep.err(f"{eid}: frame times are not {r['num_frames']} increasing values")
    if not rl:
        rep.warn(f"{eid}: no robot log (the source has none)")
        return
    if not (d / rl["path"]).exists():
        rep.err(f"{eid}: {rl['path']} missing")
        return
    ts = pq.read_table(d / rl["path"], columns=["timestamps"]).column(0).to_numpy()
    if len(ts) < 2 or not (np.diff(ts) > 0).all():
        rep.err(f"{eid}: robot log timestamps not strictly increasing")
    elif len(fts) and (fts[0] < ts[0] - 50_000_000 or fts[-1] > ts[-1] + 50_000_000):
        rep.warn(f"{eid}: the frames reach more than 50 ms outside the robot log")


def _episodes(rep: Report, d: Path, info: dict) -> List[dict]:
    """meta/episodes rows (v3.0 parquet, v2.1 episodes.jsonl), by episode_index."""
    eps: List[dict] = []
    if info["codebase_version"] == "v3.0":
        files = sorted((d / "meta/episodes").glob("*/*.parquet"))
        if not files:
            rep.err("no meta/episodes/*/*.parquet")
        for p in files:
            eps += _parquet_rows(p)
    else:
        p = d / "meta/episodes.jsonl"
        if not p.exists():
            rep.err("no meta/episodes.jsonl")
        else:
            eps = [
                json.loads(x)
                for x in p.read_text(encoding="utf-8").splitlines()
                if x.strip()
            ]
    eps.sort(key=lambda e: int(e["episode_index"]))
    return eps


def _tasks(rep: Report, d: Path, info: dict) -> List[str]:
    if info["codebase_version"] == "v3.0":
        tp = d / "meta/tasks.parquet"
        if not tp.exists():
            rep.err("no meta/tasks.parquet")
            return []
        import pyarrow.parquet as pq

        t = pq.read_table(tp)
        return (
            t.column("__index_level_0__").to_pylist()
            if "__index_level_0__" in t.column_names
            else t.column("task").to_pylist()
        )
    tp = d / "meta/tasks.jsonl"
    if not tp.exists():
        rep.err("no meta/tasks.jsonl")
        return []
    return [
        json.loads(x)["task"]
        for x in tp.read_text(encoding="utf-8").splitlines()
        if x.strip()
    ]


def check_lerobot(
    path: Union[str, Path],
    public: bool = False,
    decode: bool = True,
    lerobot: bool = False,
    forbid: Sequence[str] = (),
) -> Report:
    """Validate a LeRobot repo (v3.0 or v2.1; see the module docstring); ``public``: the
    release gate (privacy and colour findings are errors)."""
    d = Path(path)
    rep = Report(d.name)
    ip = d / "meta/info.json"
    if not ip.exists():
        rep.err("no meta/info.json")
        return rep
    info = json.loads(ip.read_text(encoding="utf-8"))
    version = info.get("codebase_version")
    if version not in ("v3.0", "v2.1"):
        rep.err(f"codebase_version {version!r}: rd convert writes v3.0 or v2.1")
        return rep
    known = LEROBOT_INFO_KEYS | (
        {"total_videos", "total_chunks"} if version == "v2.1" else set()
    )
    extra = sorted(set(info) - known)
    if extra:
        rep.warn(f"meta/info.json: keys LeRobot does not know {extra}")
    if int(info.get("fps", 0)) != spec.FPS:
        rep.warn(f"fps {info.get('fps')} (Raiden records {spec.FPS})")
    for k in ("observation.state", "action"):
        if k not in info.get("features", {}):
            rep.err(f"no feature {k}")
    eps = _episodes(rep, d, info)
    if not eps:
        return rep
    rep.checked = len(eps)
    if [int(e["episode_index"]) for e in eps] != list(range(len(eps))):
        rep.err("episodes: episode_index is not 0..E-1")
    if len(eps) != int(info["total_episodes"]):
        rep.err(f"{len(eps)} episodes, total_episodes {info['total_episodes']}")
    if sum(int(e["length"]) for e in eps) != int(info["total_frames"]):
        rep.err("episode lengths do not sum to total_frames")
    if version == "v3.0":
        pos = 0
        for e in eps:
            if int(e["dataset_from_index"]) != pos or int(
                e["dataset_to_index"]
            ) != pos + int(e["length"]):
                rep.err(
                    f"episode {e['episode_index']}: dataset_from/to_index not contiguous"
                )
            pos = int(e["dataset_to_index"])
    ids = [e.get("episode_id") for e in eps]
    if any(not i for i in ids):
        rep.err("episodes without episode_id")
    if len(set(ids)) != len(ids):
        rep.err("duplicate episode_id")
    odd = [i for i in ids if i and not _EPISODE_ID.match(i)]
    if odd:
        rep.warn(f"episode_id not <Task>__<station>_<timestamp>: {odd[:3]}")
    names = _tasks(rep, d, info)
    if names and len(names) != int(info.get("total_tasks", len(names))):
        rep.err("tasks != total_tasks")
    for e in eps:
        for task in e.get("tasks") or []:
            if names and task not in names:
                rep.err(f"episode {e['episode_index']}: task {task!r} not in the tasks")
    sp = d / "meta/stats.json"
    stats = json.loads(sp.read_text(encoding="utf-8")) if sp.exists() else {}
    if not stats:
        rep.err("no meta/stats.json")
    for k, f in info["features"].items():
        if k not in stats and k not in (
            "index",
            "episode_index",
            "task_index",
            "frame_index",
            "timestamp",
        ):
            rep.warn(f"meta/stats.json: no stats for {k}")

    rinfo = _check_extras(rep, d, info, eps)
    cams = rinfo.get("cameras") or {}
    wrists = [
        c for c, v in cams.items() if "wrist" in str(v.get("role", "")) or "wrist" in c
    ]
    if not cams:
        wrists = [
            k.split("observation.extrinsics.", 1)[1]
            for k in info["features"]
            if k.startswith("observation.extrinsics.") and "wrist" in k
        ]
    _check_data(rep, d, info, eps, wrists)
    _check_stereo(rep, info, eps, rinfo)
    if version == "v3.0":
        _video_segments(rep, d, info, eps, decode, public)
    else:
        _video_files_v21(rep, d, info, eps, decode, public)
    _check_privacy(d, rep, public, forbid)
    _check_card(d, rep, info)
    if lerobot:
        _check_with_lerobot(rep, d, eps, version)
    return rep


def _check_stereo(rep: Report, info: dict, eps: List[dict], rinfo: dict) -> None:
    feats = info["features"]
    right = [
        k
        for k in feats
        if k.startswith("observation.images.") and k.endswith("_right_eye")
    ]
    if not right:
        return
    recs = {r["episode_id"]: r for r in rinfo.get("_records") or []}
    lefts = [
        k
        for k in feats
        if feats[k]["dtype"] == "video"
        and k.startswith("observation.images.")
        and not k.endswith(("_right_eye", "_depth"))
    ]
    for k in lefts:
        if f"{k}_right_eye" not in feats:
            rep.warn(f"{k} has no right eye ({k}_right_eye)")
    for rk in right:
        lk = rk[: -len("_right_eye")]
        cam = lk.split("observation.images.", 1)[1]
        if lk not in feats:
            rep.err(f"{rk} has no left eye {lk}")
            continue
        a, b = feats[lk], feats[rk]
        for fld in (
            "video.height",
            "video.width",
            "video.codec",
            "video.fps",
            "video.pix_fmt",
        ):
            if (a.get("info") or {}).get(fld) != (b.get("info") or {}).get(fld):
                rep.err(f"{rk}: {fld} differs from {lk}")
        for e in eps:
            col = e.get("raiden/stereo")
            sc = (json.loads(col) if col else {}).get(cam)
            if not sc:
                rep.err(f"episode {e['episode_index']}: no raiden/stereo for {cam}")
                continue
            if not (
                float(sc.get("fx_px") or 0) > 0 and float(sc.get("baseline_m") or 0) > 0
            ):
                rep.err(
                    f"episode {e['episode_index']}: {cam} stereo fx / baseline missing"
                )
            if not sc.get("pairing_id"):
                rep.err(f"episode {e['episode_index']}: {cam} has no pairing id")
            r = recs.get(e.get("episode_id"))
            if r is not None:
                c = (r.get("cameras") or {}).get(cam) or {}
                if (c.get("rgb") or {}).get("pairing_id") != sc.get("pairing_id") or (
                    c.get("stereo") or {}
                ).get("pairing_id") != sc.get("pairing_id"):
                    rep.err(
                        f"episode {e['episode_index']}: {cam} rgb and right eye are not one decode"
                    )
            for f in ("from_timestamp", "to_timestamp"):
                if f"videos/{lk}/{f}" not in e:  # v2.1: one file per episode
                    continue
                if (
                    abs(float(e[f"videos/{lk}/{f}"]) - float(e[f"videos/{rk}/{f}"]))
                    > _TS_TOL
                ):
                    rep.err(f"episode {e['episode_index']}: {rk} {f} differs from {lk}")


def _check_with_lerobot(rep: Report, d: Path, eps: List[dict], version: str) -> None:
    try:
        import lerobot

        if version == "v2.1":
            from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
        else:
            from lerobot.datasets.lerobot_dataset import LeRobotDataset
    except ImportError as e:
        rep.err(f"lerobot is not importable ({e})")
        return
    import logging
    import warnings

    logged: List[str] = []

    class _Grab(logging.Handler):
        def emit(self, record):  # lerobot reports unexpected keys / columns by logging
            logged.append(f"{record.name}: {record.getMessage()}")

    grab = _Grab(level=logging.WARNING)
    logging.getLogger().addHandler(grab)
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _load_with_lerobot(
                rep, d, eps, LeRobotDataset, getattr(lerobot, "__version__", "?")
            )
    finally:
        logging.getLogger().removeHandler(grab)
    ver = getattr(lerobot, "__version__", "?")
    for w in caught:
        rep.warn(f"lerobot {ver} warned: {str(w.message)[:160]}")
    for m in logged:
        rep.warn(f"lerobot {ver} logged: {m[:160]}")


def _load_with_lerobot(
    rep: Report, d: Path, eps: List[dict], LeRobotDataset, ver: str
) -> None:
    ds = LeRobotDataset("local/check-lerobot", root=d)
    for e in eps:
        for i in (int(e["dataset_from_index"]), int(e["dataset_to_index"]) - 1):
            item = ds[i]
            if int(item["episode_index"]) != int(e["episode_index"]):
                rep.err(
                    f"lerobot {ver}: item {i} has episode {int(item['episode_index'])}"
                )
    meta_ids = [ds.meta.episodes[k]["episode_id"] for k in range(len(eps))]  # v3 + v2.1
    if meta_ids != [e["episode_id"] for e in eps]:
        rep.err(f"lerobot {ver}: ds.meta.episodes episode_id differs")


__all__ = ["Report", "check_lerobot", "format_report", "LEROBOT_INFO_KEYS"]
