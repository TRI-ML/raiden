"""Look at an episode of a LeRobot repo written by ``rd convert`` in Rerun (``rd visualize``).

The episode's segment of each mp4 is logged as a Rerun video asset with one frame reference per
row, so nothing is decoded in Python and the viewer seeks the videos itself; camera poses,
intrinsics, joints, commands, EE traces and (optionally) the robot meshes come from the data
columns. ``save=<file.rrd>`` writes a recording file instead of opening a viewer (``rerun
<file.rrd>`` opens it later).
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import List, Optional, Union

import numpy as np

from raiden.dataset import spec
from raiden.dataset.reader import Repo, RepoEpisode


def resolve_episode(
    path: Union[str, Path], episode: Optional[str] = None
) -> RepoEpisode:
    """An episode of the repo at ``path`` by episode_id or episode_index (default: the first)."""
    repo = Repo(path)
    return repo.episode(0 if episode is None else episode)


def log_episode(
    ep: RepoEpisode,
    cameras: Optional[List[str]] = None,
    robot_model: bool = True,
    stride: int = 1,
    frustum_scale: float = 0.1,
    right_eye: bool = False,
) -> None:
    """Log one episode into the current Rerun recording (``rr.init`` first)."""
    import rerun as rr

    cams = cameras or ep.cameras
    n = ep.num_frames
    frames = np.arange(0, n, max(1, stride))
    idx = [rr.TimeColumn("frame", sequence=frames)]
    rec = ep.record
    rr.log(
        "info",
        rr.TextDocument(
            "\n".join(
                [
                    f"Episode : {ep.episode_id} (episode_index {ep.index})",
                    f"Task    : {ep.task}",
                    f"Prompt  : {ep.instruction}",
                    f"Status  : {rec.get('status')}",
                    f"Cameras : {', '.join(cams)}",
                    f"Frames  : {n} ({n / ep.repo.fps:.1f} s)",
                    *[
                        f"Note    : {x}"
                        for x in (rec.get("provenance") or {}).get("notes", [])
                    ],
                ]
            ),
            media_type=rr.MediaType.TEXT,
        ),
        static=True,
    )
    rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    for cam in cams:
        ent = f"world/cameras/{cam}"
        T = ep.extrinsics(cam)[frames]
        ok = np.isfinite(T).all(axis=(1, 2))
        if ok.any():
            rr.send_columns(
                ent,
                indexes=[rr.TimeColumn("frame", sequence=frames[ok])],
                columns=rr.Transform3D.columns(
                    translation=T[ok, :3, 3], mat3x3=T[ok, :3, :3]
                ),
            )
        key = f"observation.images.{cam}"
        shape = ep.repo.info["features"][key]["shape"]
        rr.log(
            ent,
            rr.Pinhole(
                image_from_camera=ep.intrinsics(cam),
                width=shape[1],
                height=shape[0],
                image_plane_distance=frustum_scale,
            ),
            static=True,
        )
        for k, sub in ((key, "video"), (f"{key}_right_eye", "right_eye")):
            if sub == "right_eye" and (not right_eye or k not in ep.repo.video_keys):
                continue
            mp4, _ = ep.video_file(k)
            asset = rr.AssetVideo(path=str(mp4))
            rr.log(f"{ent}/{sub}", asset, static=True)
            ts = np.asarray(asset.read_frame_timestamps_nanos())
            if ep.repo.version == "v3.0":
                a = float(ep.row[f"videos/{k}/from_timestamp"])
                off = int(np.flatnonzero(ts >= (a - 1e-4) * 1e9)[0])
            else:
                off = 0
            rr.send_columns(
                f"{ent}/{sub}",
                indexes=idx,
                columns=rr.VideoFrameReference.columns_nanos(ts[off + frames]),
            )
    q = ep.column("observation.state")[frames]
    cmd = ep.column("action")[frames]
    for j, name in enumerate(spec.JOINT_NAMES):
        side, joint = name.split("_", 1)
        rr.send_columns(
            f"joints/{side}/{joint}",
            indexes=idx,
            columns=rr.Scalars.columns(scalars=q[:, j]),
        )
        rr.send_columns(
            f"commands/{side}/{joint}",
            indexes=idx,
            columns=rr.Scalars.columns(scalars=cmd[:, j]),
        )
    if "control_source" in ep.repo.info["features"]:
        cs = ep.column("control_source").reshape(-1)[frames].astype(np.float64)
        rr.send_columns(
            "dagger/control_source", indexes=idx, columns=rr.Scalars.columns(scalars=cs)
        )
    ee = ep.column("observation.ee_pose")
    for side, off, color in (("left", 0, [60, 120, 220]), ("right", 12, [220, 80, 60])):
        xyz = ee[:, off : off + 3]
        rr.log(
            f"trajectory/{side}",
            rr.LineStrips3D([xyz], colors=[color], radii=0.003),
            static=True,
        )
        R = ee[frames, off + 3 : off + 12].reshape(-1, 3, 3)
        rr.send_columns(
            f"world/ee/{side}",
            indexes=idx,
            columns=rr.Transform3D.columns(translation=xyz[frames], mat3x3=R),
        )
    if robot_model:
        try:
            from raiden.viz_utils import RobotMeshLogger

            mesh = RobotMeshLogger()
            mesh.log_static("world/left")
            mesh.log_static("world/right")
            T_lr = ep.T_left_from_right
            for k, i in enumerate(frames):
                rr.set_time("frame", sequence=int(i))
                mesh.update("world/left", q[k, :7])
                mesh.update("world/right", q[k, 7:14], T_lr)
        except Exception as e:  # noqa: BLE001 - the meshes are a nicety
            print(f"  (robot model skipped: {e})")


def visualize_episode(
    path: Union[str, Path],
    episode: Optional[str] = None,
    cameras: Optional[List[str]] = None,
    save: Optional[Union[str, Path]] = None,
    web: bool = False,
    web_port: int = 9090,
    robot_model: bool = True,
    stride: int = 1,
    right_eye: bool = False,
) -> None:
    import rerun as rr

    ep = resolve_episode(path, episode)
    print(
        f"Episode : {ep.episode_id}  ({ep.num_frames} frames, {', '.join(ep.cameras)})"
    )
    if save:
        rr.init("raiden", spawn=False)
        rr.save(str(save))
    elif web:
        from raiden.viz_utils import start_web_viewer

        _, url = start_web_viewer("raiden", web_port=web_port, grpc_port=web_port + 1)
        print(f"Open in browser: {url}")
    else:
        from raiden.viz_utils import _ensure_rerun_on_path

        _ensure_rerun_on_path()
        rr.init("raiden", spawn=True)
    log_episode(ep, cameras, robot_model, stride, right_eye=right_eye)
    if save:
        rr.disconnect()
        print(f"Wrote {save}")
    elif web:
        print("Serving - Ctrl-C to stop.")
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            pass
