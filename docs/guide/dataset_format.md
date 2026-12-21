# Dataset format

[`rd convert`](conversion.md) writes a [LeRobot](https://github.com/huggingface/lerobot) dataset,
LeRobot v3.0 by default or v2.1 with `--format v2.1` (e.g. for openpi). `LeRobotDataset` loads it
as it is. What LeRobot has no field for is stored next to it, in `meta/raiden/` and `raiden/`,
which LeRobot does not read.

## Layout

```
<repo>/
    README.md                                   # dataset card
    meta/info.json                              # features, fps (30)
    meta/episodes/  meta/tasks.parquet  meta/stats.json
    data/chunk-*/file-*.parquet                 # per-frame vectors
    videos/observation.images.<cam>/            # one video per camera
    videos/observation.images.<cam>_right_eye/  # ZED cameras: the right eye
    meta/raiden/                                # Raiden's extras (below)
    raiden/robot_logs/  raiden/frame_times/     # with --robot-logs
```

v2.1 has the same content in LeRobot v2.1's layout: one file per episode, and `meta/episodes.jsonl`.

## Features

| Key | Shape | Description |
|---|---|---|
| `observation.state` | `(14,)` float32 | Measured follower joints: `[left_arm(6), left_gripper(1), right_arm(6), right_gripper(1)]`. Joints in rad; gripper 0 = closed, 1 = open. |
| `action` | `(14,)` float32 | Commanded follower joints, same layout: the last command at or before the frame. |
| `observation.ee_pose`, `action.ee_pose` | `(24,)` float32 | Measured / commanded end-effector poses: `[l_pos(3), l_rot9(9), r_pos(3), r_rot9(9)]`. |
| `observation.extrinsics.<cam>` | `(16,)` float32 | Camera pose `T_world_from_cam`, 4×4 row-major, at that camera's capture time. |
| `observation.images.<cam>` | video | The camera's image (ZED: the rectified left eye). |
| `observation.images.<cam>_right_eye` | video | ZED cameras only: the rectified right eye. |
| `control_source`, `is_intervention` | `()` int64 | Only in recordings with operator takeover: 0 = the policy drove the frame, 1 = a human. |

Videos are AV1 in BT.601 colour. Each episode's row in `meta/episodes` also has:

| Column | Description |
|---|---|
| `episode_id` | Recording id, `<Task>__<station>_<timestamp>`. |
| `raiden/task`, `raiden/is_success` | Task name and the success label. |
| `raiden/station`, `raiden/control`, `raiden/operator_id` | Station, teleoperation mode, operator pseudonym. |
| `raiden/intrinsics` | JSON `{cam: {fx, fy, cx, cy}}` of the stored images. |
| `raiden/stereo` | JSON `{cam: {fx_px, baseline_m, rotated_180, ...}}`, for depth from the pairs. |

## Raiden's extras

**`meta/raiden/info.json`**
: Conventions, cameras, conversion options and a checksum of every extra file.

**`meta/raiden/episodes.jsonl`**
: Per episode: the calibration, each camera's intrinsics, serial and stereo calibration, quality
  and provenance.

**`meta/raiden/tasks.json`**
: Per task: the instruction and its paraphrases.

**`meta/raiden/calibration/`, `meta/raiden/robot/`**
: The calibrations and the robot model (MJCF and meshes) the poses were computed with.

**`raiden/robot_logs/`, `raiden/frame_times/`** (`--robot-logs`)
: Each recording's ~100 Hz robot log, and every camera's capture time per frame.

## Conventions

- All poses and extrinsics are in the **left-arm base** frame. In single-arm mode, the arm is the
  left arm.
- Poses are `T_world_from_x`; rotations are 3×3 matrices flattened row-major.
- Cameras use OpenCV axes: x right, y down, z forward.
- The end effector is the `grasp_site` (TCP) of the YAM model.
- `right_wrist_camera` is mounted upside down. Its images, intrinsics and extrinsics are rotated
  180°, so every image is stored upright.
- A frame's time is the ego camera's capture time; LeRobot's `timestamp` is frame index / fps.

## Loading in Python

```python
from lerobot.datasets.lerobot_dataset import LeRobotDataset

ds = LeRobotDataset("<org>/<repo>")
item = ds[120]                                     # observation.state, action, images, ...
ep = ds.meta.episodes[int(item["episode_index"])]  # episode_id, raiden/is_success, ...
```

For a v2.1 dataset, import `LeRobotDataset` from `lerobot.common.datasets.lerobot_dataset`.
Without lerobot:

```python
from raiden.dataset.reader import Repo

ep = Repo("<repo dir>").episode(0)
q = ep.column("observation.state")                  # (N, 14)
T = ep.extrinsics("left_wrist_camera")              # (N, 4, 4)
img = ep.frame("observation.images.ego_camera", 10) # HxWx3 uint8 RGB
```

`rd visualize --path <repo>` shows an episode in Rerun.

## Depth from the stereo pairs

The dataset stores the ZED cameras' rectified stereo pairs instead of depth. With Raiden's TRI
Stereo model (`uv pip install -e '.[dataset,tri-stereo]'`):

```python
import json
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from raiden.dataset.depth import pair_for_matching, upright
from raiden.depth.backends import make_predictor, predict_depth_m

ds = LeRobotDataset("<org>/<repo>")
cam, item = "right_wrist_camera", ds[120]
sc = json.loads(ds.meta.episodes[int(item["episode_index"])]["raiden/stereo"])[cam]
u8 = lambda t: (t.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)  # CHW -> HxWx3
left, right = pair_for_matching(
    u8(item[f"observation.images.{cam}"]),
    u8(item[f"observation.images.{cam}_right_eye"]),
    sc["rotated_180"],
)
pred = make_predictor("tri_stereo", tri_stereo_variant="c64")
depth_m = upright(predict_depth_m(pred, left, right, sc["fx_px"], sc["baseline_m"]), sc["rotated_180"])
# float32 metres, 0 = invalid, aligned with observation.images.<cam>
```

With another stereo model: for `rotated_180` cameras, rotate both eyes by 180° first. Then
depth = `fx_px * baseline_m / disparity`, rotated back.
