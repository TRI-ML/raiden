"""The LeRobot writer of ``rd convert``: staged episodes -> a LeRobot v3.0 or v2.1 repo.

Layouts (v3.0 checked against lerobot 0.7, v2.1 against openpi's pinned lerobot)::

    v3.0  meta/info.json, meta/stats.json, meta/tasks.parquet, meta/episodes/chunk-*/file-*.parquet
          data/chunk-*/file-*.parquet, videos/<key>/chunk-*/file-*.mp4   (episodes concatenated)
    v2.1  meta/info.json, meta/episodes.jsonl, meta/tasks.jsonl, meta/episodes_stats.jsonl,
          meta/stats.json, data/chunk-*/episode_*.parquet, videos/chunk-*/<key>/episode_*.mp4

The videos are the converter's encodes, unchanged: v2.1 copies each episode's mp4, v3.0
concatenates them by stream copy with exact pts offsets (:func:`raiden.dataset.video.concat_copy`).

Every repo keeps the recording id: ``episode_id`` is a column of meta/episodes (v3.0) and a key of
episodes.jsonl (v2.1), next to ``episode_index``, with Raiden's per-episode labels
(``raiden/*``). The rest of Raiden's extras (conventions, calibration, robot model, per-episode
records and provenance, task paraphrases, optional robot logs) are written by
:mod:`raiden.dataset.extras` into ``meta/raiden/`` and ``raiden/``, which LeRobot does not read;
``README.md`` is the dataset card (:mod:`raiden.dataset.card`).
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np

from raiden.dataset import spec, video
from raiden.dataset import extras as X
from raiden.dataset.convert import (
    ConvertOptions,
    StagedEpisode,
    _stats,
    image_key,
    right_eye_key,
)
from raiden.dataset.frames import table_to_numpy

ROBOT_TYPE = "yam_bimanual"
CODEBASE = {"v3": "v3.0", "v2.1": "v2.1"}
_INDEX_KEYS = ("timestamp", "frame_index", "episode_index", "index", "task_index")


def _vec(dtype: str, names: List[str]) -> dict:
    return {"dtype": dtype, "shape": [len(names)], "names": list(names)}


def data_features(cameras: List[str], dagger: bool) -> Dict[str, dict]:
    """The non-video features, in column order."""
    f: Dict[str, dict] = {
        "observation.state": _vec("float32", spec.JOINT_NAMES),
        "action": _vec("float32", spec.JOINT_NAMES),
        "observation.ee_pose": _vec("float32", spec.EE_NAMES),
        "action.ee_pose": _vec("float32", spec.EE_NAMES),
    }
    for cam in cameras:
        f[f"observation.extrinsics.{cam}"] = _vec("float32", spec.EXTRINSIC_NAMES)
    if dagger:
        f["control_source"] = {"dtype": "int64", "shape": [1], "names": None}
        f["is_intervention"] = {"dtype": "bool", "shape": [1], "names": None}
    for k in _INDEX_KEYS:
        f[k] = {
            "dtype": "float32" if k == "timestamp" else "int64",
            "shape": [1],
            "names": None,
        }
    return f


def video_feature(info: video.VideoInfo, color: str, fps: int = spec.FPS) -> dict:
    return {
        "dtype": "video",
        "shape": [info.height, info.width, 3],
        "names": ["height", "width", "channels"],
        "info": {
            "video.height": info.height,
            "video.width": info.width,
            "video.codec": info.codec,
            "video.pix_fmt": info.pix_fmt or "yuv420p",
            "video.is_depth_map": False,
            "video.fps": fps,
            "video.channels": 3,
            "has_audio": False,
        },
    }


def feature_doc(
    cameras: List[str], stereo_cams: List[str], dagger: bool
) -> Dict[str, str]:
    """What each feature holds (meta/raiden/info.json ``features``, the card's table)."""
    conv = X.conventions()
    d = {
        "observation.state": conv["state"].split(" = ", 1)[1],
        "action": conv["action"].split(" = ", 1)[1],
        "observation.ee_pose": "FK(measured joints) at the EE site, both arms in the world "
        "frame: [L xyz, L rot9 row-major, R xyz, R rot9] (m)",
        "action.ee_pose": "FK(commanded joints), same layout",
        "timestamp": "s from the episode start (frame_index / fps)",
    }
    for cam in cameras:
        d[f"observation.extrinsics.{cam}"] = (
            f"T_world_from_cam of {cam}, 4x4 row-major (OpenCV axes), at its own capture time"
            + (
                "; FK(joints) + hand-eye"
                if "wrist" in cam
                else "; calibrated, constant"
            )
        )
        d[image_key(cam)] = (
            f"{cam}: the rectified left eye, upright, RGB"
            if cam in stereo_cams
            else f"{cam}: the colour image, upright, RGB"
        )
        if cam in stereo_cams:
            d[right_eye_key(cam)] = (
                f"{cam}: the rectified right eye of the same decode (the pair's right image)"
            )
    if dagger:
        d["control_source"] = (
            "HG-DAgger: 0 = the policy drove this frame, 1 = a human took over"
        )
        d["is_intervention"] = "control_source == 1"
    return d


def _hf_schema(features: dict, list_type: str = "List"):
    """pyarrow schema + the ``huggingface`` metadata ``datasets`` writes for fixed-length vectors:
    ``List(length=n)`` (datasets >= 4, lerobot 0.7, v3.0) or ``Sequence(length=n)`` (datasets 3,
    what v2.1 readers such as openpi's lerobot pin use; datasets 4 still reads it)."""
    import pyarrow as pa

    types = {"float32": pa.float32(), "int64": pa.int64(), "bool": pa.bool_()}
    fields, hf = [], {}
    for k, ft in features.items():
        if ft["dtype"] == "video":
            continue
        dt = types[ft["dtype"]]
        if list(ft["shape"]) == [1]:
            fields.append(pa.field(k, dt))
            hf[k] = {"dtype": ft["dtype"], "_type": "Value"}
        else:
            fields.append(
                pa.field(
                    k,
                    pa.list_(
                        pa.field("element" if list_type == "List" else "item", dt),
                        ft["shape"][0],
                    ),
                )
            )
            hf[k] = {
                "feature": {"dtype": ft["dtype"], "_type": "Value"},
                "length": ft["shape"][0],
                "_type": list_type,
            }
    meta = {b"huggingface": json.dumps({"info": {"features": hf}}).encode()}
    return pa.schema(fields, metadata=meta)


def _table(cols: Dict[str, np.ndarray], schema):
    import pyarrow as pa

    arrays = []
    for f in schema:
        a = cols[f.name]
        if pa.types.is_fixed_size_list(f.type):
            flat = pa.array(
                np.ascontiguousarray(a, dtype=np.float32).reshape(-1), f.type.value_type
            )
            arrays.append(pa.FixedSizeListArray.from_arrays(flat, type=f.type))
        else:
            arrays.append(pa.array(np.asarray(a).reshape(-1), f.type))
    return pa.Table.from_arrays(arrays, schema=schema)


def _aggregate(stats_list: List[dict]) -> dict:
    """lerobot's aggregate_feature_stats: exact mean/std, count-weighted quantiles."""
    means = np.stack([s["mean"] for s in stats_list])
    var = np.stack([s["std"] ** 2 for s in stats_list])
    counts = np.stack([s["count"] for s in stats_list]).astype(np.float64)
    total = counts.sum(axis=0)
    c = counts
    while c.ndim < means.ndim:
        c = c[..., None]
    mean = (means * c).sum(axis=0) / total
    variance = ((var + (means - mean) ** 2) * c).sum(axis=0) / total
    out = {
        "min": np.min(np.stack([s["min"] for s in stats_list]), axis=0),
        "max": np.max(np.stack([s["max"] for s in stats_list]), axis=0),
        "mean": mean,
        "std": np.sqrt(variance),
        "count": total.astype(np.int64),
    }
    for k in ("q01", "q10", "q50", "q90", "q99"):
        out[k] = (np.stack([s[k] for s in stats_list]) * c).sum(axis=0) / total
    return out


def _jsonable(stats: dict) -> dict:
    return {
        k: {s: np.asarray(v).tolist() for s, v in d.items()} for k, d in stats.items()
    }


def _tasks_parquet(path: Path, tasks: List[str]) -> None:
    """meta/tasks.parquet the way pandas writes it: task strings as the index, task_index column."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    pandas_meta = {
        "index_columns": ["__index_level_0__"],
        "column_indexes": [
            {
                "name": None,
                "field_name": None,
                "pandas_type": "unicode",
                "numpy_type": "object",
                "metadata": {"encoding": "UTF-8"},
            }
        ],
        "columns": [
            {
                "name": "task_index",
                "field_name": "task_index",
                "pandas_type": "int64",
                "numpy_type": "int64",
                "metadata": None,
            },
            {
                "name": None,
                "field_name": "__index_level_0__",
                "pandas_type": "unicode",
                "numpy_type": "object",
                "metadata": None,
            },
        ],
        "creator": {"library": "pyarrow", "version": pa.__version__},
        "pandas_version": "2.2.3",
    }
    schema = pa.schema(
        [("task_index", pa.int64()), ("__index_level_0__", pa.string())],
        metadata={b"pandas": json.dumps(pandas_meta).encode()},
    )
    t = pa.table(
        {
            "task_index": pa.array(range(len(tasks)), pa.int64()),
            "__index_level_0__": pa.array(tasks, pa.string()),
        },
        schema=schema,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(t, path)


def _episodes_table(rows: List[dict]):
    """meta/episodes as a table; columns that are null in every row are typed as strings."""
    import pyarrow as pa

    t = pa.Table.from_pylist(rows)
    for i, f in enumerate(t.schema):
        if pa.types.is_null(f.type):
            t = t.set_column(
                i, pa.field(f.name, pa.string()), t.column(i).cast(pa.string())
            )
    return t


class LeRobotWriter:
    """Adds staged episodes to a LeRobot repo in order (:meth:`add`), then writes the metadata,
    the extras and the card (:meth:`finish`)."""

    def __init__(
        self,
        out: Union[str, Path],
        opts: ConvertOptions,
        cameras: List[str],
        dagger: bool,
        fps: int = spec.FPS,
        log=print,
    ):
        self.out = Path(out)
        self.fps = int(fps)
        self.opts = opts
        self.version = CODEBASE[opts.format]
        self.cameras = list(cameras)
        self.dagger = dagger
        self.log = log
        self.features = data_features(self.cameras, dagger)
        self.schema = _hf_schema(
            self.features, "List" if self.version == "v3.0" else "Sequence"
        )
        self.video_keys: Optional[List[str]] = None  # fixed by the first episode
        self.vfeat: Dict[str, dict] = {}
        self.stereo_cams: List[str] = []
        self.tasks: List[str] = []
        self.records: List[dict] = []
        self.ep_rows: List[dict] = []
        self.all_stats: List[dict] = []
        self.calibrations: Dict[str, dict] = {}
        self.index = 0
        self.out.mkdir(parents=True, exist_ok=True)
        # v3.0 state: data file buffer and per-key video parts
        self._data_buf: List = []
        self._data_rows = 0
        self._data_ci = self._data_fi = 0
        self._row_bytes = 16 + sum(
            4 * ft["shape"][0]
            for ft in self.features.values()
            if ft["dtype"] != "video"
        )
        self._vid: Dict[str, dict] = {}
        self._pending: Dict[str, List[int]] = {}

    # ── per episode ──────────────────────────────────────────────────────────

    def _check_videos(self, ep: StagedEpisode) -> Dict[str, video.VideoInfo]:
        infos = {k: video.probe(p) for k, p in ep.videos.items()}
        if self.video_keys is None:
            keys = []
            for cam in self.cameras:
                keys.append(image_key(cam))
                if right_eye_key(cam) in infos:
                    keys.append(right_eye_key(cam))
                    self.stereo_cams.append(cam)
            self.video_keys = keys
            for k in keys:
                self.vfeat[k] = video_feature(infos[k], self.opts.color, self.fps)
                self._vid[k] = {"ci": 0, "fi": 0, "parts": [], "infos": [], "bytes": 0}
                self._pending[k] = []
        if sorted(infos) != sorted(self.video_keys):
            raise ValueError(
                f"{ep.episode_id}: video keys {sorted(infos)} differ from the dataset's "
                f"{sorted(self.video_keys)}"
            )
        for k, inf in infos.items():
            want = self.vfeat[k]["shape"][:2]
            if [inf.height, inf.width] != want or inf.codec != self.vfeat[k]["info"][
                "video.codec"
            ]:
                raise ValueError(
                    f"{ep.episode_id}: {k} is {inf.width}x{inf.height} {inf.codec}, the "
                    f"dataset's {want[1]}x{want[0]} {self.vfeat[k]['info']['video.codec']}"
                )
            if inf.num_frames != ep.num_frames:
                raise ValueError(f"{ep.episode_id}: {k} has {inf.num_frames} frames")
        return infos

    def add(self, ep: StagedEpisode) -> int:
        """Add one episode; returns its episode_index."""
        infos = self._check_videos(ep)
        k = len(self.records)
        if ep.instruction not in self.tasks:
            self.tasks.append(ep.instruction)
        ti = self.tasks.index(ep.instruction)
        n = ep.num_frames
        cols = dict(ep.columns)
        cols["episode_index"] = np.full(n, k, dtype=np.int64)
        cols["index"] = np.arange(self.index, self.index + n, dtype=np.int64)
        cols["task_index"] = np.full(n, ti, dtype=np.int64)
        st_ep = {key: _stats(cols[key]) for key in self.features}
        st_ep.update(ep.image_stats)
        table = _table(cols, self.schema)
        rec = dict(ep.record)
        rec = {"episode_index": k, **rec, "task_index": ti}
        if self.opts.robot_logs:
            rec.update(X.copy_robot_logs(ep, self.out))
        if rec.get("calib_id") and ep.calibration is not None:
            self.calibrations[rec["calib_id"]] = ep.calibration
        dropped: List[str] = []
        rec = X.public_copy(rec, dropped, ep.episode_id)
        if dropped:
            self.log(f"  {ep.episode_id}: left out {len(dropped)} internal field(s)")
        if self.version == "v3.0":
            row = self._add_v30(ep, k, ti, table, infos)
        else:
            row = self._add_v21(ep, k, ti, table)
        row.update(ep.columns_meta)
        for key, s in st_ep.items():
            if self.version == "v3.0":
                for sk, v in s.items():
                    row[f"stats/{key}/{sk}"] = np.asarray(v).tolist()
        self.ep_rows.append(row)
        self.all_stats.append(st_ep)
        self.records.append(rec)
        self.index += n
        return k

    def _add_v30(self, ep, k, ti, table, infos) -> dict:
        n = ep.num_frames
        if (
            self._data_rows
            and (self._data_rows + n) * self._row_bytes
            > self.opts.data_file_mb * 1024 * 1024
        ):
            self._flush_data()
            self._data_fi += 1
            if self._data_fi == self.opts.chunks_size:
                self._data_ci, self._data_fi = self._data_ci + 1, 0
        self._data_buf.append(table)
        self._data_rows += n
        row = {
            "episode_index": k,
            "tasks": [ep.instruction],
            "length": n,
            "data/chunk_index": self._data_ci,
            "data/file_index": self._data_fi,
            "dataset_from_index": self.index,
            "dataset_to_index": self.index + n,
        }
        for key in self.video_keys:
            st = self._vid[key]
            inf = infos[key]
            if (
                st["parts"]
                and st["bytes"] + inf.size_bytes > self.opts.video_file_mb * 1024 * 1024
            ):
                self._flush_video(key)
                st["fi"] += 1
                if st["fi"] == self.opts.chunks_size:
                    st["ci"], st["fi"] = st["ci"] + 1, 0
            # the staged file is moved aside: the staging dir is removed after add()
            part = self.out / X.STAGING_PARTS / f"{key}__{k:06d}.mp4"
            part.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(ep.videos[key]), part)
            st["parts"].append(part)
            st["infos"].append(video.probe(part))
            st["bytes"] += inf.size_bytes
            row[f"videos/{key}/chunk_index"] = st["ci"]
            row[f"videos/{key}/file_index"] = st["fi"]
            self._pending[key].append(k)
        row["meta/episodes/chunk_index"] = 0
        row["meta/episodes/file_index"] = 0
        return row

    def _add_v21(self, ep, k, ti, table) -> dict:
        import pyarrow.parquet as pq

        chunk = k // self.opts.chunks_size
        p = self.out / f"data/chunk-{chunk:03d}/episode_{k:06d}.parquet"
        p.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, p)
        for key in self.video_keys:
            dst = self.out / f"videos/chunk-{chunk:03d}/{key}/episode_{k:06d}.mp4"
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(ep.videos[key]), dst)
        return {"episode_index": k, "tasks": [ep.instruction], "length": ep.num_frames}

    def _flush_data(self) -> None:
        import pyarrow as pa
        import pyarrow.parquet as pq

        if not self._data_buf:
            return
        p = (
            self.out
            / f"data/chunk-{self._data_ci:03d}/file-{self._data_fi:03d}.parquet"
        )
        p.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.concat_tables(self._data_buf), p)
        self._data_buf, self._data_rows = [], 0

    def _flush_video(self, key: str) -> None:
        st = self._vid[key]
        if not st["parts"]:
            return
        p = self.out / f"videos/{key}/chunk-{st['ci']:03d}/file-{st['fi']:03d}.mp4"
        spans = video.concat_copy(st["parts"], p, st["infos"])
        by_k = {r["episode_index"]: r for r in self.ep_rows}
        for kk, (a, b) in zip(self._pending[key], spans):
            r = by_k[kk]  # flushed before the next episode's part is added
            r[f"videos/{key}/from_timestamp"] = a
            r[f"videos/{key}/to_timestamp"] = b
        for part in st["parts"]:
            Path(part).unlink(missing_ok=True)
        st["parts"], st["infos"], st["bytes"] = [], [], 0
        self._pending[key] = []

    # ── the repo ─────────────────────────────────────────────────────────────

    def finish(self) -> dict:
        """Write meta/, the extras and the card; returns meta/info.json."""
        import pyarrow.parquet as pq

        if not self.records:
            raise ValueError("no episodes were added")
        out = self.out
        features = dict(self.features)
        features.update(self.vfeat)
        # LeRobot lists the video keys before the index columns
        order = [k for k in self.features if k not in _INDEX_KEYS] + list(self.vfeat)
        features = {k: features[k] for k in order + list(_INDEX_KEYS)}
        keys = list(self.all_stats[0])
        stats = {key: _aggregate([s[key] for s in self.all_stats]) for key in keys}
        n_eps, n_frames = len(self.records), int(self.index)
        if self.version == "v3.0":
            self._flush_data()
            for key in self.video_keys:
                self._flush_video(key)
            shutil.rmtree(out / X.STAGING_PARTS, ignore_errors=True)
            p = out / "meta/episodes/chunk-000/file-000.parquet"
            p.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(_episodes_table(self.ep_rows), p)
            _tasks_parquet(out / "meta/tasks.parquet", self.tasks)
            info = {
                "codebase_version": "v3.0",
                "robot_type": ROBOT_TYPE,
                "total_episodes": n_eps,
                "total_frames": n_frames,
                "total_tasks": len(self.tasks),
                "chunks_size": self.opts.chunks_size,
                "data_files_size_in_mb": self.opts.data_file_mb,
                "video_files_size_in_mb": self.opts.video_file_mb,
                "fps": self.fps,
                "splits": {"train": f"0:{n_eps}"},
                "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
                "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
                "features": features,
            }
        else:
            meta = out / "meta"
            meta.mkdir(parents=True, exist_ok=True)
            (meta / "episodes.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in self.ep_rows), encoding="utf-8"
            )
            (meta / "tasks.jsonl").write_text(
                "".join(
                    json.dumps({"task_index": i, "task": t}) + "\n"
                    for i, t in enumerate(self.tasks)
                ),
                encoding="utf-8",
            )
            (meta / "episodes_stats.jsonl").write_text(
                "".join(
                    json.dumps({"episode_index": i, "stats": _jsonable(s)}) + "\n"
                    for i, s in enumerate(self.all_stats)
                ),
                encoding="utf-8",
            )
            n_chunks = (n_eps + self.opts.chunks_size - 1) // self.opts.chunks_size
            info = {
                "codebase_version": "v2.1",
                "robot_type": ROBOT_TYPE,
                "total_episodes": n_eps,
                "total_frames": n_frames,
                "total_tasks": len(self.tasks),
                "total_videos": n_eps * len(self.video_keys),
                "total_chunks": n_chunks,
                "chunks_size": self.opts.chunks_size,
                "fps": self.fps,
                "splits": {"train": f"0:{n_eps}"},
                "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
                "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
                "features": features,
            }
        (out / "meta/stats.json").write_text(
            json.dumps(_jsonable(stats), indent=1), encoding="utf-8"
        )
        (out / "meta/info.json").write_text(
            json.dumps(info, indent=4), encoding="utf-8"
        )
        X.write_extras(
            out,
            info,
            self.records,
            self.tasks,
            self.calibrations,
            cameras=self.cameras,
            stereo_cams=self.stereo_cams,
            features=feature_doc(self.cameras, self.stereo_cams, self.dagger),
            meta_columns=sorted(
                {
                    c
                    for r in self.ep_rows
                    for c in r
                    if c == "episode_id" or c.startswith("raiden/")
                }
            ),
            opts=self.opts,
        )
        if self.opts.card:
            from raiden.dataset.card import write_card

            write_card(out, repo_id=self.opts.repo_id)
        return info


def episode_map(repo: Union[str, Path]) -> Dict[int, str]:
    """episode_index -> episode_id of a repo (v3.0 or v2.1): the pairing key for evals."""
    import pyarrow.parquet as pq

    repo = Path(repo)
    if (repo / "meta/episodes.jsonl").exists():
        return {
            int(x["episode_index"]): x["episode_id"]
            for x in map(
                json.loads,
                (repo / "meta/episodes.jsonl").read_text(encoding="utf-8").splitlines(),
            )
        }
    out = {}
    for p in sorted((repo / "meta/episodes").glob("*/*.parquet")):
        t = pq.read_table(p, columns=["episode_index", "episode_id"])
        for r in t.to_pylist():
            out[int(r["episode_index"])] = r["episode_id"]
    return out


__all__ = ["LeRobotWriter", "episode_map", "table_to_numpy"]
