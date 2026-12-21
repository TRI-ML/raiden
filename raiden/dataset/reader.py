"""Read a LeRobot repo written by ``rd convert`` (v3.0 or v2.1) without lerobot.

``rd visualize`` and ``rd replay`` use it; it is also the quickest way to look at an episode::

    from raiden.dataset.reader import Repo

    repo = Repo("my-dataset")
    ep = repo.episode("ToastBread__taro_2026-09-08T11-16-52.805070")   # or an episode_index
    q = ep.column("observation.state")            # (N, 14) measured joints
    T = ep.extrinsics("left_wrist_camera")         # (N, 4, 4) camera poses, world frame
    img = ep.frame("observation.images.ego_camera", 10)   # HxWx3 uint8 RGB (our own decode)

Frames are decoded with PyAV (:class:`raiden.dataset.video.VideoReader`), the vectors come from
the data parquet files, the labels from meta/episodes and ``meta/raiden/episodes.jsonl``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Union

import numpy as np

from raiden.dataset import extras as X
from raiden.dataset.frames import table_to_numpy

_TS_TOL = 1e-4


class Repo:
    def __init__(self, path: Union[str, Path]):
        self.path = Path(path)
        ip = self.path / "meta/info.json"
        if not ip.exists():
            raise FileNotFoundError(
                f"{self.path}: no meta/info.json (not a LeRobot repo)"
            )
        self.info = json.loads(ip.read_text(encoding="utf-8"))
        self.version = self.info["codebase_version"]
        if self.version not in ("v3.0", "v2.1"):
            raise ValueError(f"{self.path}: codebase_version {self.version}")
        self.fps = float(self.info["fps"])
        if self.version == "v3.0":
            import pyarrow.parquet as pq

            rows: List[dict] = []
            for p in sorted((self.path / "meta/episodes").glob("*/*.parquet")):
                rows += pq.read_table(p).to_pylist()
        else:
            rows = [
                json.loads(x)
                for x in (self.path / "meta/episodes.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
                if x.strip()
            ]
        self.rows = sorted(rows, key=lambda r: int(r["episode_index"]))
        rp = self.path / X.EPISODES_JSONL
        self.records: Dict[int, dict] = (
            {int(r["episode_index"]): r for r in X.read_records(self.path)}
            if rp.exists()
            else {}
        )
        ri = self.path / X.INFO_JSON
        self.raiden_info: dict = (
            json.loads(ri.read_text(encoding="utf-8")) if ri.exists() else {}
        )
        self._tables: Dict[Path, object] = {}

    def __len__(self) -> int:
        return len(self.rows)

    @property
    def episode_ids(self) -> List[str]:
        return [r.get("episode_id") or str(r["episode_index"]) for r in self.rows]

    @property
    def video_keys(self) -> List[str]:
        return [k for k, f in self.info["features"].items() if f["dtype"] == "video"]

    @property
    def cameras(self) -> List[str]:
        """Cameras with a (left-eye) image key, in the repo's order."""
        return [
            k.split("observation.images.", 1)[1]
            for k in self.video_keys
            if not k.endswith("_right_eye")
        ]

    def episode(self, key: Union[int, str]) -> "RepoEpisode":
        """By episode_index (int or digits) or episode_id."""
        if isinstance(key, (int, np.integer)) or (
            isinstance(key, str) and key.isdigit()
        ):
            k = int(key)
            if not 0 <= k < len(self.rows):
                raise KeyError(f"episode_index {k} not in [0, {len(self.rows)})")
            return RepoEpisode(self, self.rows[k])
        for r in self.rows:
            if r.get("episode_id") == key:
                return RepoEpisode(self, r)
        raise KeyError(f"no episode {key!r}")

    def __iter__(self) -> Iterator["RepoEpisode"]:
        for r in self.rows:
            yield RepoEpisode(self, r)

    def _table(self, p: Path):
        if p not in self._tables:
            import pyarrow.parquet as pq

            self._tables = {p: pq.read_table(p)}  # keep one file in memory
        return self._tables[p]


class RepoEpisode:
    def __init__(self, repo: Repo, row: dict):
        self.repo = repo
        self.row = row
        self.index = int(row["episode_index"])
        self.episode_id = row.get("episode_id") or str(self.index)
        self.num_frames = int(row["length"])
        self.record: dict = repo.records.get(self.index, {})
        self._readers: Dict[str, object] = {}

    def __len__(self) -> int:
        return self.num_frames

    @property
    def task(self) -> str:
        return self.record.get("task") or self.row.get("raiden/task") or ""

    @property
    def instruction(self) -> str:
        return (self.row.get("tasks") or [""])[0]

    @property
    def cameras(self) -> List[str]:
        return self.repo.cameras

    # ── vectors ──────────────────────────────────────────────────────────────

    def _data(self):
        info, k = self.repo.info, self.index
        if self.repo.version == "v3.0":
            p = self.repo.path / info["data_path"].format(
                chunk_index=int(self.row["data/chunk_index"]),
                file_index=int(self.row["data/file_index"]),
            )
            t = self.repo._table(p)
            idx = table_to_numpy(t, "index")
            a = int(np.searchsorted(idx, int(self.row["dataset_from_index"])))
            return t.slice(a, self.num_frames)
        cs = int(info.get("chunks_size") or 1000)
        p = self.repo.path / info["data_path"].format(
            episode_chunk=k // cs, episode_index=k
        )
        return self.repo._table(p)

    def column(self, name: str) -> np.ndarray:
        """A data column as (N,) or (N, D) numpy."""
        return table_to_numpy(self._data(), name)

    def extrinsics(self, cam: str) -> np.ndarray:
        """(N, 4, 4) T_world_from_cam of ``cam`` (float64)."""
        return (
            self.column(f"observation.extrinsics.{cam}")
            .astype(np.float64)
            .reshape(-1, 4, 4)
        )

    def intrinsics(self, cam: str) -> np.ndarray:
        """3x3 K of ``cam``'s images (meta/episodes ``raiden/intrinsics``)."""
        k = json.loads(self.row.get("raiden/intrinsics") or "{}").get(cam) or (
            (self.record.get("cameras") or {}).get(cam) or {}
        ).get("intrinsics")
        if not k:
            raise KeyError(f"{self.episode_id}: no intrinsics for {cam}")
        return np.array(
            [[k["fx"], 0.0, k["cx"]], [0.0, k["fy"], k["cy"]], [0.0, 0.0, 1.0]]
        )

    def stereo_calib(self, cam: str) -> dict:
        """``fx_px``, ``baseline_m``, ``rotated_180``, ``pairing_id``, ``missing`` of a ZED camera."""
        sc = json.loads(self.row.get("raiden/stereo") or "{}").get(cam)
        if sc is None:
            raise KeyError(f"{self.episode_id}: no stereo pair for {cam}")
        return sc

    @property
    def T_left_from_right(self) -> Optional[np.ndarray]:
        T = self.record.get("T_left_from_right")
        return None if T is None else np.asarray(T, dtype=np.float64)

    # ── video ────────────────────────────────────────────────────────────────

    def video_file(self, key: str) -> tuple:
        """(path, index of this episode's first frame in that file) of video ``key``."""
        info, k = self.repo.info, self.index
        if self.repo.version == "v2.1":
            cs = int(info.get("chunks_size") or 1000)
            p = self.repo.path / info["video_path"].format(
                episode_chunk=k // cs, video_key=key, episode_index=k
            )
            return p, 0
        p = self.repo.path / info["video_path"].format(
            video_key=key,
            chunk_index=int(self.row[f"videos/{key}/chunk_index"]),
            file_index=int(self.row[f"videos/{key}/file_index"]),
        )
        return p, int(
            round(float(self.row[f"videos/{key}/from_timestamp"]) * self.repo.fps)
        )

    def _reader(self, key: str):
        from raiden.dataset import video

        if key not in self._readers:
            p, off = self.video_file(key)
            r = video.VideoReader(p)
            t = r.info.pts.astype(np.float64) * float(r.info.time_base)
            if self.repo.version == "v3.0":
                a = float(self.row[f"videos/{key}/from_timestamp"])
                off = int(np.flatnonzero(t >= a - _TS_TOL)[0])
            self._readers[key] = (r, off)
        return self._readers[key]

    def frame(self, key: str, i: int) -> np.ndarray:
        """Frame ``i`` of video ``key``: HxWx3 uint8 RGB (PyAV, colour tags honoured)."""
        if not 0 <= i < self.num_frames:
            raise IndexError(
                f"{self.episode_id}: frame {i} not in [0, {self.num_frames})"
            )
        r, off = self._reader(key)
        return r.get(off + i)

    def iter_frames(self, key: str) -> Iterator[np.ndarray]:
        for i in range(self.num_frames):
            yield self.frame(key, i)

    def close(self) -> None:
        for r, _ in self._readers.values():
            r.close()
        self._readers = {}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __repr__(self) -> str:
        return (
            f"RepoEpisode({self.index}, {self.episode_id!r}, {self.num_frames} frames)"
        )


def open_repo(path: Union[str, Path]) -> Repo:
    return Repo(path)


__all__ = ["Repo", "RepoEpisode", "open_repo"]
