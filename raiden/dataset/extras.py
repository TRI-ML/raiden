"""Raiden's extras inside a LeRobot repo: ``meta/raiden/`` and the optional ``raiden/`` side folder.

What LeRobot has no field for lives next to its files, in files its loaders never open
(``meta/raiden/`` is not matched by their ``meta/episodes`` glob, ``raiden/`` is outside ``meta/``,
``data/`` and ``videos/``)::

    meta/raiden/info.json                    entry point: extension version, conventions, cameras
                                             and feature keys, stations, sha256 of the files below
    meta/raiden/episodes.jsonl               one line per episode_index: labels, calibration,
                                             cameras, stereo calib, provenance, raw sha256s
    meta/raiden/tasks.json                   per LeRobot task_index: Raiden task, recorded
                                             instruction, original instructions, paraphrases
    meta/raiden/calibration/<calib_id>.json  each calibration snapshot once (runtime base frame)
    meta/raiden/robot/yam_bimanual/          robot.json + the MJCF (and meshes) every pose was
                                             computed with
    raiden/robot_logs/<episode_id>.parquet   [robot_logs] the native ~100 Hz robot log, verbatim
    raiden/frame_times/<episode_id>.parquet  [robot_logs] frame_index, timestamp_ns, ts_ns.<cam>:
                                             the frames' capture times on the robot log's clock

The most-used labels are also columns of LeRobot's meta/episodes (:data:`EPISODE_COLUMNS`).
Nothing internal is written: no operator names, no S3 URIs, no absolute paths (:func:`public_copy`
drops them).
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path
from typing import Dict, List, Optional

from raiden.dataset import spec

#: name and version of these extras (a minor bump only adds files or keys)
EXTENSION = "raiden-lerobot"
EXTENSION_VERSION = "1.1.0"
META_DIR = "meta/raiden"
INFO_JSON = f"{META_DIR}/info.json"
EPISODES_JSONL = f"{META_DIR}/episodes.jsonl"
TASKS_JSON = f"{META_DIR}/tasks.json"
CALIBRATION_DIR = f"{META_DIR}/calibration"
ROBOT_DIR = f"{META_DIR}/robot/yam_bimanual"
ROBOT_LOGS_DIR = "raiden/robot_logs"
FRAME_TIMES_DIR = "raiden/frame_times"
#: the v3 writer's per-episode video parts until they are concatenated (removed at the end)
STAGING_PARTS = ".raiden_convert/videos"

#: meta/episodes columns Raiden adds (next to LeRobot's), with their meaning
EPISODE_COLUMNS: Dict[str, str] = {
    "episode_id": "the recording id <Task>__<station>_<timestamp> (the pairing key; unique)",
    "raiden/task": "Raiden task name (e.g. ToastBread); LeRobot's task is the instruction",
    "raiden/is_success": "the operator's label: true = success",
    "raiden/station": "station id (taro, russet, yukon)",
    "raiden/control": "teleoperation mode (leader = leader arms, spacemouse, dagger, ...)",
    "raiden/operator_id": "operator pseudonym op_<10 hex> (HMAC of the name; null if unknown)",
    "raiden/intrinsics": "JSON {cam: {fx, fy, cx, cy}}: pinhole K of each camera's images (px)",
    "raiden/stereo": "JSON {cam: {fx_px, baseline_m, rotated_180, pairing_id, missing}}: what "
    "depth from each camera's rectified pair needs (ZED cameras)",
    "raiden/split": "train / val (when the dataset defines a split)",
}

PRIVATE_KEYS = {"internal", "operator", "teacher", "teacher_name", "operator_name"}

_LEAK = re.compile(
    r"s3://|(?<![\w.~-])/(?:home|Users|tmp|mnt|var|private|opt|scratch|root)/|(?<!\w)~/"
)


def leaks(text: str) -> List[str]:
    """Substrings of ``text`` that look internal: S3 URIs, home / temp paths."""
    return [m.group(0) for m in _LEAK.finditer(text)]


def public_copy(obj, dropped: Optional[List[str]] = None, path: str = ""):
    """A copy without ``internal`` / name keys and without strings that leak S3 URIs or local
    paths (their keys are dropped and listed in ``dropped``)."""
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            p = f"{path}.{k}" if path else str(k)
            if k in PRIVATE_KEYS:
                if dropped is not None:
                    dropped.append(p)
                continue
            if isinstance(v, str) and leaks(v):
                if dropped is not None:
                    dropped.append(p)
                continue
            out[k] = public_copy(v, dropped, p)
        return out
    if isinstance(obj, list):
        out_l = []
        for i, v in enumerate(obj):
            if isinstance(v, str) and leaks(v):
                if dropped is not None:
                    dropped.append(f"{path}[{i}]")
                continue
            out_l.append(public_copy(v, dropped, f"{path}[{i}]"))
        return out_l
    return obj


def sha256_file(path, bufsize: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(bufsize), b""):
            h.update(chunk)
    return h.hexdigest()


def conventions(
    command_interp: str = spec.DEFAULT_COMMAND_INTERP,
    color: str = spec.COLOR,
    fps: int = spec.FPS,
) -> dict:
    """Frames, units, EE site, joint order, gripper and the action definition of a dataset."""
    return {
        "world_frame": f"{spec.WORLD_FRAME}: the left arm's base, in the frame Raiden's FK uses "
        "(raiden.calibration.base_frame.RUNTIME); every pose of the dataset is in it",
        "right_arm_base": "T_left_from_right per episode (meta/raiden/episodes.jsonl)",
        "poses": "T_world_from_x. Camera poses (observation.extrinsics.<cam>): 4x4 row-major, "
        "16 floats. EE poses: xyz + rot9 row-major, 12 floats per arm",
        "camera_axes": "OpenCV: x right, y down, z forward",
        "images": "rectified (ZED), upright; right_wrist_camera is mounted upside down and its "
        "frames, K and extrinsics have the 180-degree rotation folded in (rotated_180)",
        "units": {
            "length": "m",
            "angle": "rad",
            "gripper": "normalized position, 0 = closed, 1 = open",
            "time": "s from the episode start (LeRobot timestamp = frame_index / fps); the "
            "robot logs and frame times are int64 ns, Unix epoch, one clock",
            "depth": "mm",
        },
        "fps": fps,
        "ee_site": f"{spec.EE_SITE} (TCP) of i2rt's YAM + linear-4310 model "
        f"({ROBOT_DIR}); {spec.FLANGE_BODY} is the flange",
        "fk_model": spec.FK_MODEL,
        "joint_order": list(spec.JOINT_NAMES),
        "arm_order": "left, right",
        "gripper": "normalized, 0 = closed, 1 = open",
        "state": "observation.state = measured follower joints [L j1-6, L gripper, R j1-6, "
        "R gripper], linear interpolation of the ~100 Hz robot log at the frame time",
        "action": "action = commanded follower joints, same layout"
        + (
            ": the last command at or before the frame time (sample-and-hold), i.e. what the "
            "controller was commanding when the frame was captured"
            if command_interp == "hold"
            else ": commands linearly interpolated at the frame time"
        )
        + "; the full-rate commands are in the robot logs",
        "command_interp": command_interp,
        "frame_time": "the reference camera's (ego) capture time of each frame; every camera's "
        "own capture time is in raiden/frame_times (wrist extrinsics use it)",
        "video": "BT.601 (SMPTE 170M), limited range: every decoder returns the same colours"
        if color == "bt601"
        else "BT.709, limited range: decoders that ignore the tag (PyAV 15, OpenCV) "
        "use BT.601 instead",
    }


def copy_robot_logs(ep, out: Path) -> dict:
    """raiden/robot_logs/<id>.parquet + raiden/frame_times/<id>.parquet from a staged episode."""
    rec: dict = {}
    eid = ep.episode_id
    for key, src, base in (
        ("robot_log", ep.robot_log, ROBOT_LOGS_DIR),
        ("frame_times", ep.frame_times, FRAME_TIMES_DIR),
    ):
        if src is None:
            rec[key] = None
            continue
        dst = Path(out) / base / f"{eid}.parquet"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), dst)
        rec[key] = {
            "path": f"{base}/{eid}.parquet",
            **(ep.record.get(key) or {}),
            "sha256": sha256_file(dst),
        }
    return rec


def write_robot_model(dest: Path, include_meshes: bool = True) -> dict:
    """``dest``: the MJCF every FK in the dataset used (+ meshes) and robot.json."""
    from raiden._xml_paths import get_yam_4310_linear_xml_path

    dest.mkdir(parents=True, exist_ok=True)
    src = Path(get_yam_4310_linear_xml_path())
    xml = src.read_text(encoding="utf-8")
    meshes = {}
    if include_meshes:
        (dest / "meshes").mkdir(exist_ok=True)

    def repl(m):
        p = Path(m.group(1))
        if not include_meshes or not p.exists():
            return f'file="meshes/{p.name}"'
        dst = dest / "meshes" / p.name
        if not dst.exists():
            shutil.copyfile(p, dst)
        meshes[p.name] = sha256_file(dst)
        return f'file="meshes/{p.name}"'

    xml = re.sub(r'file="([^"]+\.(?:stl|STL|obj|OBJ))"', repl, xml)
    (dest / "yam_linear_4310.xml").write_text(xml, encoding="utf-8")
    info = {
        "fk_model": spec.FK_MODEL,
        "mjcf": "yam_linear_4310.xml",
        "mjcf_sha256": sha256_file(dest / "yam_linear_4310.xml"),
        "meshes": meshes if include_meshes else "not included",
        "ee_site": spec.EE_SITE,
        "flange_body": spec.FLANGE_BODY,
        "joints": spec.ARM_JOINTS,
        "gripper": "normalized position, 0 = closed, 1 = open (one value per arm)",
        "arms": {
            "left": {"base_frame": "left_arm_base (= world)"},
            "right": {
                "base_frame": "right_arm_base; T_left_from_right per episode in "
                "meta/raiden/episodes.jsonl"
            },
        },
        "source": "i2rt yam.xml + linear_4310.xml via i2rt.robots.utils.combine_arm_and_gripper_xml",
    }
    (dest / "robot.json").write_text(
        json.dumps(info, indent=2) + "\n", encoding="utf-8"
    )
    return info


def write_tasks(
    out: Path,
    lerobot_tasks: List[str],
    records: List[dict],
    annotations: Optional[Dict[str, dict]] = None,
) -> list:
    """meta/raiden/tasks.json: per LeRobot task_index, the Raiden task and its paraphrases."""
    ann = annotations or {}
    rows = []
    for i, instr in enumerate(lerobot_tasks):
        names = sorted({r["task"] for r in records if r["instruction"] == instr})
        row = {
            "task_index": i,
            "task": instr,
            "raiden_task": names[0] if len(names) == 1 else names,
            "instruction": instr,
            "instructions_original": [],
            "paraphrases": [],
            "num_episodes": sum(1 for r in records if r["instruction"] == instr),
        }
        for n in names:
            a = ann.get(n) or {}
            row["instructions_original"] += list(a.get("original") or [])
            row["paraphrases"] += list(a.get("randomized") or [])
        if not row["instructions_original"]:
            row["instructions_original"] = [instr]
        rows.append(row)
    p = out / TASKS_JSON
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")
    return rows


def file_hashes(out: Path) -> Dict[str, str]:
    """sha256 of every file of meta/raiden/ (but info.json) and raiden/."""
    res = {}
    for base in (out / META_DIR, out / "raiden"):
        if not base.exists():
            continue
        for p in sorted(base.rglob("*")):
            rel = p.relative_to(out).as_posix()
            if p.is_file() and rel != INFO_JSON:
                res[rel] = sha256_file(p)
    return res


def write_extras(
    out: Path,
    lr_info: dict,
    records: List[dict],
    tasks: List[str],
    calibrations: Dict[str, dict],
    cameras: List[str],
    stereo_cams: List[str],
    features: Dict[str, str],
    meta_columns: List[str],
    opts,
) -> dict:
    """meta/raiden/: episodes.jsonl, tasks.json, calibration/, robot/ and info.json (last)."""
    from raiden.dataset import geometry
    from raiden.dataset.convert import code_versions, image_key, right_eye_key

    out = Path(out)
    p = out / EPISODES_JSONL
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in records),
        encoding="utf-8",
    )
    write_tasks(out, tasks, records, opts.annotations)
    cdir = out / CALIBRATION_DIR
    cdir.mkdir(parents=True, exist_ok=True)
    for cid, snap in sorted(calibrations.items()):
        if geometry.calibration_id(snap) != cid:
            raise ValueError(f"calibration {cid}: content does not hash to its id")
        (cdir / f"{cid}.json").write_text(
            json.dumps(public_copy(snap), indent=2) + "\n", encoding="utf-8"
        )
    robot = write_robot_model(out / ROBOT_DIR)
    stations = sorted({r["station"] for r in records if r.get("station")})
    r0 = records[0]
    paper = dict(opts.extra_info.get("paper_station_names") or {})
    info = {
        "extension": EXTENSION,
        "extension_version": EXTENSION_VERSION,
        "description": "Raiden's extras of this LeRobot dataset, in files LeRobot does not "
        "read: meta/raiden/ (this folder) and raiden/ (robot logs)",
        "lerobot": {"codebase_version": lr_info.get("codebase_version")},
        "source": {
            "format": "raiden raw recordings (rd record)",
            "converter": "rd convert (raiden.dataset.convert)",
        },
        "export": {
            "format": opts.format,
            "stereo": bool(stereo_cams),
            "robot_logs": bool(opts.robot_logs),
            "cameras": list(cameras),
            "episodes": len(records),
            "frames": int(sum(r["num_frames"] for r in records)),
            "include_failures": bool(opts.include_failures),
            "codec": opts.codec,
            "color": opts.color,
            "code": public_copy(code_versions()),
        },
        "conventions": conventions(
            opts.command_interp, opts.color, int(lr_info.get("fps") or spec.FPS)
        ),
        "stations": {
            "ids": stations,
            "paper_names": {s: paper[s] for s in stations if s in paper},
        },
        "cameras": {
            cam: {
                "role": r0["cameras"][cam]["role"],
                "kind": r0["cameras"][cam].get("kind"),
                "width": r0["cameras"][cam]["width"],
                "height": r0["cameras"][cam]["height"],
                "rotated_180": bool(r0["cameras"][cam]["rotated_180"]),
                "keys": {
                    "rgb": image_key(cam),
                    "right_eye": right_eye_key(cam) if cam in stereo_cams else None,
                    "extrinsics": f"observation.extrinsics.{cam}",
                },
            }
            for cam in cameras
        },
        "features": features,
        "meta_episodes_columns": meta_columns,
        "files": {
            "episodes": EPISODES_JSONL,
            "tasks": TASKS_JSON,
            "calibration": CALIBRATION_DIR,
            "robot": ROBOT_DIR,
            "robot_logs": ROBOT_LOGS_DIR if opts.robot_logs else None,
            "frame_times": FRAME_TIMES_DIR if opts.robot_logs else None,
        },
        "calibration_ids": sorted(calibrations),
        "robot": {
            k: robot.get(k)
            for k in ("fk_model", "mjcf", "mjcf_sha256", "ee_site", "flange_body")
        },
        "robot_logs": (
            {
                "path": ROBOT_LOGS_DIR + "/<episode_id>.parquet",
                "content": "robot_data.npz of the recording, verbatim: the native ~100 Hz robot "
                "log (timestamps int64 ns; leader / follower joint_pos, vel, eff and gripper "
                "pos, vel, eff; follower_*_joint_pos_7d and follower_*_joint_cmd; "
                "control_source on HG-DAgger rollouts)",
                "frame_times": FRAME_TIMES_DIR + "/<episode_id>.parquet: frame_index, "
                "timestamp_ns (the frame time), sync_skew_ms, ts_ns.<cam> (each camera's "
                "capture time); same clock as the robot log",
            }
            if opts.robot_logs
            else None
        ),
        "stereo": (
            {
                "cameras": list(stereo_cams),
                "keys": {c: right_eye_key(c) for c in stereo_cams},
                "eye": "right (rectified); the left eye is observation.images.<cam>",
                "pairing": "both eyes from one grab of the ZED SDK's SVO2 playback; "
                "raiden/stereo pairing_id per episode and camera",
                "to_match": "decode both eyes with the same decoder; rotated_180 cameras: rotate "
                "both by 180 degrees (img[::-1, ::-1]) to get the pair as the sensor saw it, run "
                "the stereo model on it and rotate the depth back; depth = fx_px * baseline_m / "
                "disparity (raiden.dataset.depth.pair_for_matching / upright)",
                "per_episode": "meta/episodes column raiden/stereo: fx_px, baseline_m, "
                "rotated_180, pairing_id, missing; meta/raiden/episodes.jsonl "
                "cameras.<cam>.stereo has the rest",
            }
            if stereo_cams
            else None
        ),
        **{k: v for k, v in opts.extra_info.items() if k != "paper_station_names"},
    }
    info["sha256"] = file_hashes(out)
    p = out / INFO_JSON
    p.write_text(json.dumps(public_copy(info), indent=1) + "\n", encoding="utf-8")
    return info


def read_records(repo: Path) -> List[dict]:
    p = Path(repo) / EPISODES_JSONL
    return [
        json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()
    ]


__all__ = [
    "EXTENSION",
    "EXTENSION_VERSION",
    "EPISODE_COLUMNS",
    "conventions",
    "leaks",
    "public_copy",
    "read_records",
    "write_extras",
]
