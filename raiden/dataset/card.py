"""The Hugging Face dataset card (``README.md``) of a LeRobot repo written by ``rd convert``.

Everything on the card is read from the repo itself (``meta/info.json``, ``meta/raiden/``, the
file sizes), so :func:`write_card` re-writes it at any time. The licence and the citation are
placeholders until they are decided (the check warns about them).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

from raiden.dataset import extras as X

#: the lerobot versions each codebase was loaded back with: ``LeRobotDataset`` frames of both eyes
#: bit-identical to raiden's own decode (torchcodec and pyav backends), vectors exact
#: (docs/guide/conversion.md)
VERIFIED_LEROBOT = {
    "v3.0": ("0.7.1",),
    "v2.1": ("0cf8648 (openpi's pin)",),
}
DEFAULT_TITLE = "Raiden 2.0: bimanual YAM demonstrations"
LICENSE_TODO = "TODO-not-decided"


def _size_category(n: int) -> str:
    for lim, name in (
        (1_000, "n<1K"),
        (10_000, "1K<n<10K"),
        (100_000, "10K<n<100K"),
        (1_000_000, "100K<n<1M"),
        (10_000_000, "1M<n<10M"),
        (100_000_000, "10M<n<100M"),
    ):
        if n < lim:
            return name
    return "100M<n<1B"


def _bytes(paths) -> int:
    return sum(p.stat().st_size for p in paths if p.is_file())


def _gb(b: int) -> str:
    if b >= 1e8:
        return f"{b / 1e9:.2f} GB"
    return f"{b / 1e6:.1f} MB" if b >= 1e5 else f"{b / 1e3:.0f} kB"


def sizes(export_dir: Union[str, Path]) -> Dict[str, int]:
    """Bytes per part of the repo: each video key, data/, meta/ (LeRobot's), meta/raiden/, raiden/."""
    d = Path(export_dir)
    out: Dict[str, int] = {}
    keys = sorted(
        {p.name for p in (d / "videos").glob("observation.*") if p.is_dir()}
        | {p.name for p in (d / "videos").glob("chunk-*/observation.*") if p.is_dir()}
    )
    for k in keys:
        out[f"videos/{k}"] = _bytes(
            list((d / "videos" / k).rglob("*"))
            + list((d / "videos").glob(f"chunk-*/{k}/*"))
        )
    out["data"] = _bytes((d / "data").rglob("*"))
    meta_all = _bytes((d / "meta").rglob("*"))
    raiden_meta = _bytes((d / X.META_DIR).rglob("*"))
    out["meta (LeRobot)"] = meta_all - raiden_meta
    out[X.META_DIR] = raiden_meta
    for side in (X.ROBOT_LOGS_DIR, X.FRAME_TIMES_DIR):
        if (d / side).exists():
            out[side] = _bytes((d / side).rglob("*"))
    out["total"] = _bytes(p for p in d.rglob("*") if p.name != "README.md")
    return out


def _yaml(info: dict, license_name: str, tags: Sequence[str], title: str) -> List[str]:
    return [
        "---",
        "license: other",
        f"license_name: {license_name}",
        "task_categories:",
        "- robotics",
        "tags:",
        *[f"- {t}" for t in tags],
        "size_categories:",
        f"- {_size_category(int(info['total_frames']))}",
        f"pretty_name: {json.dumps(title)}",
        "configs:",
        "- config_name: default",
        "  data_files: data/*/*.parquet",
        "---",
    ]


def _table(header: Sequence[str], rows: List[Sequence[str]]) -> List[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return out


def _load_snippet(version: str, repo: str) -> List[str]:
    if version == "v2.1":
        return [
            "```python",
            "# lerobot with codebase v2.1, e.g. openpi's pin",
            "from lerobot.common.datasets.lerobot_dataset import LeRobotDataset",
            "",
            f'ds = LeRobotDataset("{repo}")',
            "item = ds[0]                                   # one frame: images (float CHW in [0, 1]), state, action",
            'ep = ds.meta.episodes[int(item["episode_index"])]',
            'ep["episode_id"], ep["raiden/is_success"], ep["raiden/station"]   # the recording id and labels',
            "```",
        ]
    return [
        "```python",
        "from lerobot.datasets.lerobot_dataset import LeRobotDataset",
        "",
        f'ds = LeRobotDataset("{repo}")',
        "item = ds[0]                                   # one frame: images (float CHW in [0, 1]), state, action",
        'ep = ds.meta.episodes[int(item["episode_index"])]',
        'ep["episode_id"], ep["raiden/is_success"], ep["raiden/station"]   # the recording id and labels',
        "```",
    ]


def card_text(
    export_dir: Union[str, Path],
    repo_id: Optional[str] = None,
    license_name: str = LICENSE_TODO,
    verified_with: Optional[Sequence[str]] = None,
    title: str = DEFAULT_TITLE,
) -> str:
    d = Path(export_dir)
    info = json.loads((d / "meta/info.json").read_text(encoding="utf-8"))
    rinfo = json.loads((d / X.INFO_JSON).read_text(encoding="utf-8"))
    recs = X.read_records(d)
    tasks = json.loads((d / X.TASKS_JSON).read_text(encoding="utf-8"))
    repo = repo_id or "<org>/<repo>"
    version = info["codebase_version"]
    verified = list(verified_with or VERIFIED_LEROBOT.get(version) or [])
    feats = info["features"]
    cams = rinfo["cameras"]
    hours = sum(float(r.get("duration_s") or 0) for r in recs) / 3600.0
    stations = sorted({r["station"] for r in recs if r.get("station")})
    stereo = bool(rinfo.get("stereo"))
    logs = rinfo.get("robot_logs")
    exp = rinfo.get("export") or {}
    color = exp.get("color", "bt601")
    dagger = "control_source" in feats
    kinds = sorted({c.get("kind") or "?" for c in cams.values()})
    kind_names = {"zed": "ZED", "realsense": "RealSense", "simcam": "simulated"}
    n_ok = sum(1 for r in recs if r.get("is_success"))
    sz = sizes(d)
    flags = (
        (" --format v2.1" if version == "v2.1" else "")
        + (" --robot-logs" if logs else "")
        + (" --include-failures" if n_ok != len(recs) else "")
    )

    L: List[str] = _yaml(
        info, license_name, ["LeRobot", "robotics", "bimanual", "yam", "raiden"], title
    )
    L += [
        "",
        f"# {title}",
        "",
        f"{info['total_episodes']} "
        + ("teleoperated demonstrations" if not dagger else "episodes")
        + f" ({hours:.{2 if hours >= 1 else 3}f} h, "
        f"{info['total_frames']:,} frames at {info['fps']} fps"
        + (f", {n_ok} labelled success" if n_ok != len(recs) else "")
        + f") of {len(tasks)} task(s) on "
        f"{len(stations)} bimanual YAM station(s), recorded with "
        "[Raiden](https://github.com/TRI-ML/raiden): "
        f"{len(cams)} "
        + "/".join(kind_names.get(k, k) for k in kinds)
        + " cameras"
        + (" (the ZED cameras as rectified stereo pairs)" if stereo else "")
        + ", the joints and commands of both arms, every camera's pose per frame"
        + (" and the full-rate robot logs" if logs else "")
        + ".",
        "",
        "## Format",
        "",
        "A [LeRobot](https://github.com/huggingface/lerobot) dataset, "
        f"`codebase_version` **{version}**"
        + (
            ", checked with lerobot " + " and ".join(f"`{v}`" for v in verified)
            if verified
            else ""
        )
        + ": `LeRobotDataset` loads it as it is. Raiden's extras (calibration, robot model, "
        "per-episode labels and provenance, task paraphrases"
        + (", robot logs" if logs else "")
        + ") sit in files LeRobot does not read: `meta/raiden/`"
        + (" and `raiden/`" if logs else "")
        + f" ({rinfo['extension']} {rinfo['extension_version']}).",
        "",
        f"It was converted from the raw recordings with `rd convert{flags}`: every camera "
        "decoded once, the frames on the cameras' capture-time grid, the robot log sampled at "
        "the frame times.",
        "",
        "## Load it",
        "",
    ]
    L += _load_snippet(version, repo)
    L += [
        "",
        "**Decoding.** The videos are AV1, "
        + (
            "BT.601 (SMPTE 170M, limited range), so every decoder (torchcodec, PyAV, "
            "OpenCV / ffmpeg defaults) returns the same colours."
            if color == "bt601"
            else "BT.709: decoders that ignore the tag (PyAV 15, OpenCV) use the BT.601 "
            "matrix instead (colours up to ~20 levels off)."
        )
        + " On Ubuntu 22.04's FFmpeg 4.4, torchcodec fails in DataLoader workers (on any AV1 "
        'LeRobot dataset); `video_backend="pyav"` works there.',
        "",
    ]
    if version == "v3.0":
        L += [
            "`lerobot-edit-dataset` (delete_episodes, split, merge) writes `meta/episodes` "
            "without the `episode_id` and `raiden/` columns and does not copy `meta/raiden/`; "
            "the episodes it keeps are in their original order, so map them back through this "
            "repo's `meta/raiden/episodes.jsonl`.",
            "",
        ]
    L += [
        "The extras are plain JSON / Parquet:",
        "",
        "```python",
        "import json, pandas as pd",
        "from huggingface_hub import snapshot_download",
        "",
        f'root = snapshot_download("{repo}", repo_type="dataset", allow_patterns=["meta/*", "meta/raiden/**"])',
        'episodes = pd.read_json(f"{root}/meta/raiden/episodes.jsonl", lines=True)   # labels + provenance',
        'tasks = json.load(open(f"{root}/meta/raiden/tasks.json"))                  # paraphrases',
        "```",
        "",
        "## Cameras",
        "",
    ]
    rows = []
    for cam, c in cams.items():
        keys = c["keys"]
        ks = [f"`{keys['rgb']}`"]
        if keys.get("right_eye"):
            ks.append(f"`{keys['right_eye']}`")
        codec = feats[keys["rgb"]]["info"]["video.codec"]
        rows.append(
            [
                f"`{cam}`",
                c["role"],
                kind_names.get(c.get("kind"), c.get("kind") or ""),
                "<br>".join(ks),
                f"{c['width']}x{c['height']}",
                codec,
                "mounted upside down: images, K and pose rotated 180° (upright)"
                if c["rotated_180"]
                else "",
            ]
        )
    L += _table(["camera", "role", "kind", "keys", "size", "codec", "note"], rows)
    L += [
        "",
        "`observation.images.<cam>` is the rectified left eye (ZED) or the colour image"
        + (
            "; `observation.images.<cam>_right_eye` the rectified right eye of the same "
            "decode, so each ZED camera is a rectified stereo pair (shared K, baseline per "
            "episode in `meta/episodes` column `raiden/stereo`)"
            if stereo
            else ""
        )
        + ". Every stream is encoded once from the decoded recording (AV1 CRF 26, a keyframe "
        "every 30 frames, "
        + ("BT.601" if color == "bt601" else "BT.709")
        + ")"
        + (
            f", episodes concatenated per key into files of up to "
            f"{info.get('video_files_size_in_mb', '?')} MB."
            if version == "v3.0"
            else ", one file per episode and key."
        ),
        "",
        "## Features",
        "",
    ]
    rows = []
    for k, ft in feats.items():
        if ft["dtype"] == "video" or k in (
            "frame_index",
            "episode_index",
            "index",
            "task_index",
        ):
            continue
        rows.append(
            [f"`{k}`", ft["dtype"], str(ft["shape"]), rinfo["features"].get(k, "")]
        )
    L += _table(["key", "dtype", "shape", "content"], rows)
    L += [
        "",
        "Vector names are in `meta/info.json` (`names`): joints `[left_joint_1..6, left_gripper, "
        "right_joint_1..6, right_gripper]`, EE poses `[left_x, left_y, left_z, left_r00..r22, "
        "right_...]`, camera poses `T00..T33`.",
        "",
        "## Episodes",
        "",
        ("`meta/episodes`" if version == "v3.0" else "`meta/episodes.jsonl`")
        + " has LeRobot's columns plus these (one row per episode):",
        "",
    ]
    L += _table(
        ["column", "content"],
        [
            [f"`{k}`", v]
            for k, v in X.EPISODE_COLUMNS.items()
            if k in rinfo.get("meta_episodes_columns", X.EPISODE_COLUMNS)
        ],
    )
    by_task: Dict[str, dict] = {}
    for r in recs:
        t = by_task.setdefault(
            r["task"], {"n": 0, "ok": 0, "s": 0.0, "stations": set()}
        )
        t["n"] += 1
        t["ok"] += int(bool(r.get("is_success")))
        t["s"] += float(r.get("duration_s") or 0)
        t["stations"].add(r.get("station"))
    L += ["", "Per task:", ""]
    L += _table(
        ["task", "episodes", "successes", "hours", "station"],
        [
            [
                f"`{t}`",
                v["n"],
                v["ok"],
                f"{v['s'] / 3600:.{2 if v['s'] >= 3600 else 3}f}",
                ", ".join(sorted(s for s in v["stations"] if s)),
            ]
            for t, v in sorted(by_task.items())
        ],
    )
    names = rinfo.get("stations", {}).get("paper_names") or {}
    if names:
        L += [
            "",
            "`raiden/station` is the station's id; the Raiden 2.0 paper calls the stations "
            + ", ".join(
                f"{v} (`{k}`)" for k, v in sorted(names.items(), key=lambda kv: kv[1])
            )
            + ", by the tasks recorded on them.",
        ]
    if dagger:
        L += [
            "",
            "HG-DAgger rollouts carry per-frame labels: `control_source` (0 = the policy drove, "
            "1 = a human took over) and `is_intervention`; weight or select the human frames "
            "with them when training.",
        ]
    L += [
        "",
        "## Raiden extensions",
        "",
    ]
    ext_rows = [
        [
            f"`{X.INFO_JSON}`",
            "entry point: conventions, cameras and keys, feature meanings, "
            "stations, sha256 of every extra file",
        ],
        [
            f"`{X.EPISODES_JSONL}`",
            "one line per `episode_index`: `episode_id`, task, instruction "
            "as recorded, status / `is_success`, station, control mode, operator pseudonym, "
            "gripper, calibration id, `T_left_from_right`, per camera K, pose source, which "
            "source frames became the episode's frames and how they were decoded, stereo "
            "calib (fx, baseline, pairing id), quality, provenance (raw sha256s, code versions)",
        ],
        [
            f"`{X.TASKS_JSON}`",
            "per LeRobot `task_index`: the Raiden task, the instruction as "
            "recorded, the original instructions and paraphrases",
        ],
        [
            f"`{X.CALIBRATION_DIR}/<calib_id>.json`",
            "each calibration snapshot once (hand-eye, "
            "camera poses, arm bases), in the world frame; `calib_id` per episode",
        ],
        [
            f"`{X.ROBOT_DIR}/`",
            "`robot.json` and the MJCF (+ meshes) every pose was computed with",
        ],
    ]
    if logs:
        ext_rows += [
            [
                f"`{X.ROBOT_LOGS_DIR}/<episode_id>.parquet`",
                "the native ~100 Hz robot log, verbatim: "
                "`timestamps` (int64 ns) and every recorded array (leader / follower joints, "
                "velocities, efforts, grippers, commands)",
            ],
            [
                f"`{X.FRAME_TIMES_DIR}/<episode_id>.parquet`",
                "per frame: `timestamp_ns` (the frame "
                "time) and `ts_ns.<cam>` (each camera's capture time) on the robot log's clock",
            ],
        ]
    L += _table(["file", "content"], ext_rows)
    conv = rinfo["conventions"]
    L += [
        "",
        "## Conventions",
        "",
        f"- **World frame:** {conv['world_frame']}. {conv['poses']}.",
        f"- **Cameras:** {conv['camera_axes']} axes; {conv['images']}.",
        f"- **EE site:** {conv['ee_site']}.",
        f"- **Joints:** {', '.join(conv['joint_order'])}; rad. **Gripper:** {conv['units']['gripper']}.",
        f"- **State:** {conv['state']}.",
        f"- **Action:** {conv['action']}.",
        f"- **Time:** {conv['units']['time']}. Frame time: {conv['frame_time']}.",
    ]
    if stereo:
        L += [
            "",
            "## Depth from the stereo pairs",
            "",
            "The dataset ships the rectified pairs instead of depth. Depth = `fx_px * "
            "baseline_m / disparity`, with `fx_px` and `baseline_m` per episode and camera in "
            "`raiden/stereo`; cameras with `rotated_180` must be rotated back before matching "
            "(and the depth rotated upright again). With "
            "[Raiden](https://github.com/TRI-ML/raiden) and its TRI Stereo model "
            "(a checkout of the repo, `uv pip install -e '.[dataset,tri-stereo]'`):",
            "",
            "```python",
            "import json, numpy as np",
            "from lerobot."
            + ("common." if version == "v2.1" else "")
            + "datasets.lerobot_dataset import LeRobotDataset",
            "from raiden.dataset.depth import pair_for_matching, upright",
            "from raiden.depth.backends import make_predictor, predict_depth_m",
            "",
            f'ds = LeRobotDataset("{repo}")',
            'cam, item = "right_wrist_camera", ds[120]',
            'sc = json.loads(ds.meta.episodes[int(item["episode_index"])]["raiden/stereo"])[cam]',
            "u8 = lambda t: (t.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)  # CHW [0, 1] -> HxWx3 RGB",
            "left, right = pair_for_matching(",
            '    u8(item[f"observation.images.{cam}"]), u8(item[f"observation.images.{cam}_right_eye"]), sc["rotated_180"]',
            ")  # BGR, the sensor's orientation",
            'pred = make_predictor("tri_stereo", tri_stereo_variant="c64")',
            'depth_m = upright(predict_depth_m(pred, left, right, sc["fx_px"], sc["baseline_m"]), sc["rotated_180"])',
            "# (720, 1280) float32 m, 0 = invalid, aligned with observation.images.<cam> and its K",
            '# (meta/episodes column raiden/intrinsics); frames listed in sc["missing"] are not a pair',
            "```",
            "",
            "Decode both eyes with the same decoder. TRI Stereo c64 takes ~29 ms per pair on an "
            "RTX A6000; depth from these AV1 pairs is within 0.22 % (median) of depth from the "
            "uncompressed pairs.",
        ]
    L += ["", "## Sizes", ""]
    L += _table(
        ["part", "size"],
        [[f"`{k}`" if k != "total" else "**total**", _gb(v)] for k, v in sz.items()],
    )
    L += [
        "",
        "## License",
        "",
        f"TODO: not decided yet (`license_name: {license_name}`).",
        "",
        "## Citation",
        "",
        "```bibtex",
        "@misc{raiden2,",
        "  title  = {TODO},",
        "  author = {TODO},",
        "  year   = {2026},",
        "}",
        "```",
        "",
    ]
    return "\n".join(L)


def write_card(export_dir: Union[str, Path], **kw) -> Path:
    """Write ``README.md`` of the export (replacing an existing one)."""
    p = Path(export_dir) / "README.md"
    p.write_text(card_text(export_dir, **kw), encoding="utf-8")
    return p


def front_matter(text: str) -> Optional[dict]:
    """The card's YAML header as a dict (None when there is none)."""
    import yaml

    if not text.startswith("---\n"):
        return None
    end = text.find("\n---", 4)
    if end < 0:
        return None
    return yaml.safe_load(text[4:end]) or {}


__all__ = ["VERIFIED_LEROBOT", "card_text", "write_card", "front_matter", "sizes"]
