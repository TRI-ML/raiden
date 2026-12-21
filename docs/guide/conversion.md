# Convert

`rd convert` turns raw recordings (the `data/raw/<task>/<recording>/` folders `rd record` writes)
into a [LeRobot](https://github.com/huggingface/lerobot) dataset: **LeRobot v3.0** by default, or
the same content as **LeRobot v2.1** with `--format v2.1` (what openpi / pi0.5 read). Every
camera is decoded once and encoded once; the joints, commands, end-effector poses and every
camera's pose per frame go into the data columns; Raiden's calibration, robot model and
per-episode labels go into `meta/raiden/`, which LeRobot does not read.

```bash
rd convert --out my-dataset                  # LeRobot v3.0 (the default)
rd convert --out my-dataset-v21 --format v2.1    # LeRobot v2.1 (openpi / pi0.5)
```

--8<-- "assets/fig/conversion.svg"

*Cameras and joints share one wall clock. Each frame is one frame of the reference camera, with
the other cameras' frames captured nearest to it and the joints interpolated to its time.*

The repo it writes, its features and its extras are described on
[Dataset format](dataset_format.md).

## Usage

Include the `dataset` extra alongside your [camera extras](installation/index.md#install-rd).
For example, a ZED station needs `uv tool install --reinstall -e ".[zed,dataset]"`.
Keep any controller and depth extras you already use in the same list.

Without `--task` an fzf selector lists the tasks of `./data/raw/` (Tab toggles, Enter confirms,
`*** ALL TASKS ***` converts everything):

```bash
rd convert --out my-dataset                              # pick the tasks
rd convert --out my-dataset --task ToastBread HangMugs   # these tasks
rd convert --out my-dataset --task all                   # every task
rd convert --out my-dataset --data-dir /mnt/robot_data   # reads /mnt/robot_data/raw/
rd convert --out my-dataset --task ToastBread --episodes 0003 0007
```

| Option | Default | Description |
|---|---|---|
| `--out` | *required* | the dataset directory to write; must be new or empty |
| `--format` | `v3` | `v3` (LeRobot v3.0) or `v2.1` |
| `--data-dir` | `data` | root data directory; the recordings are in `<data-dir>/raw/<task>/` |
| `--task` | fzf | task folders to convert, or `all` |
| `--episodes` | all | only these recordings: folder names (`0007`), `<task>/<folder>` or episode ids |
| `--cameras` | all | the cameras to include (default: every camera of the first recording) |
| `--no-stereo` | stereo on | leave out the ZED cameras' right eyes |
| `--include-failures` | off | also convert recordings not labelled success |
| `--robot-logs` | off | also write the ~100 Hz robot logs and the frames' capture times (`raiden/`) |
| `--jobs` | `1` | recordings converted in parallel (processes; each opens its own ZED SDK) |

Every recording of the dataset must have the selected cameras, recorded in the same format and
at the same size. The episodes are written in the order of the tasks and recording folders.

### Which recordings

`rd convert` reads the label of each recording from its `metadata.json`: the `status` the
[console](console.md) or the leader arm's buttons set, or for HG-DAgger rollouts their
`verdict`. Only **successes** are converted. `--include-failures` converts the rest too
(failures, pending, unlabelled); every episode carries its label (`raiden/is_success`).

The episode id is `<task>__<station>_<timestamp>`, the recording's name on S3; it stays the key
of the episode in every format (`episode_id`).

### At the end: the check

`rd convert` checks the repo it wrote (`raiden.dataset.check.check_lerobot`) and exits non-zero
on an error: every episode's data rows and video frames, the stereo pairs, the BT.601 colour
tags, the extras and their sha256, and that nothing private got in (S3 URIs, home paths,
operator names). The licence and citation placeholders of the card are warnings.

## What happens to a recording

**Cameras, decoded once.** `cameras/<cam>.svo2` (ZED), `.bag` (RealSense) or a plugin format
such as raiden-sim's `.simcam` are all decoded together, in capture order. Every frame of the
reference camera (`ego_camera`, else the first) is a frame of the episode, with each other
camera's frame captured nearest to it. The cameras run free, so the frames of one episode frame
are up to half a frame (16.7 ms) apart; each camera's own capture time is kept. A camera that
dropped that frame skips it for all cameras, and no frame is used twice. Frames outside the
robot log are dropped, so every frame's joints are interpolated, never extrapolated.

**Stereo pairs (ZED).** The ZED SDK rectifies both eyes of each grab. The left eye becomes
`observation.images.<cam>`, the right eye of the same grab `observation.images.<cam>_right_eye`:
a rectified pair with the same K, ready for stereo matching. RealSense and simulated cameras
have the colour image only.

**Videos.** Every stream is encoded once: AV1 (SVT-AV1 preset 6, CRF 26, a keyframe every 30
frames, no B-frames, yuv420p), **BT.601** (SMPTE 170M, limited range), so every decoder gives
the same colours. `right_wrist_camera` is mounted upside down: its images, K and pose are
rotated by 180° (upright). Five frames of every stream are decoded back and compared with the
image they came from: a vertical shift of 0.1 px or more fails the recording (it would bias
depth from the pairs). The pair's own vertical disparity (the SDK's rectification) is recorded
and warned about.

**Vectors** on the frame times, from `robot_data.npz` (~100 Hz):

| | |
|---|---|
| `observation.state` | measured follower joints `[L j1–6, L gripper, R j1–6, R gripper]`, linear interpolation |
| `action` | commanded joints, same layout: the last command at or before the frame (what the controller was commanding when the frame was captured) |
| `observation.ee_pose`, `action.ee_pose` | FK of those joints at the grasp site, both arms in the left arm's base frame |
| `observation.extrinsics.<cam>` | `T_world←cam` per frame: fixed cameras their calibrated pose; wrists `T_world←base · FK(q + dq) · E`, with q at the camera's own capture time |
| `control_source`, `is_intervention` | recordings with operator takeover (HG-DAgger): who drove each frame (the nearest sample of the log, never interpolated) |

The world frame is the left arm's base (in single-arm mode the one arm is the left arm); the
calibration snapshot of each recording is converted into the frame Raiden's FK uses. All frames
and layouts are listed on [Dataset format](dataset_format.md#conventions).

**Labels and provenance** (`meta/raiden/episodes.jsonl`): task, instruction as recorded, status,
station, control mode, gripper, an operator pseudonym (HMAC of the name, salted with
`$RAIDEN_DATASET_SALT`; names are never written), the calibration id, per camera the K, how the
pose was obtained, which source frames became the episode's frames and how they were decoded,
and the sha256 of every raw file (checked against the recording's `manifest.json` when it has
one).

## Time and size

Measured on a 48-core workstation with an RTX A6000 (ZED SDK 5.0.5), two 4-camera ZED
recordings (34 s): one process converts a second of recording in about 3.3 s (the four cameras
decode on their own threads; the eight AV1 encodes take ~40 CPU-seconds per second of
recording) and peaks at ~11 GB of memory (the eight SVT-AV1 encoders). `--jobs` converts
several recordings at once. The dataset is ~4 GB per hour of recording with the right eyes and
the robot logs (the left eyes half of it).

The frame rate is the recordings' (`camera_fps` in `metadata.json`, 30 on the stations; one rate
per dataset).

!!! note "Depth"
    The dataset ships the rectified pairs, not depth: compute it with the released TRI Stereo
    model, see [Depth from the stereo pairs](dataset_format.md#depth-from-the-stereo-pairs).
