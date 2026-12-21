# Teleoperation and recording

Practice with `rd teleop` first: the followers track your
[controller](controllers/index.md), nothing is saved, and the controller's
start button (or **q**) sends the arms home and exits. `--visualize` opens a
Rerun viewer with the camera panels and the robot's contour overlay from the
calibration; `--3d` adds the 3D scene.

--8<-- "assets/fig/record_flow.svg"

*A session is a loop of takes. An unmarked take stays pending; the pedal or Ctrl-C during a take is the soft stop.*

```bash
rd teleop
rd teleop --control spacemouse --visualize
```

## Overview

The `rd record` command records a full teleoperation demonstration:

- **Camera data** at 30 fps - ZED cameras write `.svo2` files; RealSense
  cameras write `.bag` files. Both formats store the raw sensor stream
  (stereo pair + depth) and are converted to a LeRobot dataset afterwards
  with `rd convert`.
- **Robot joint data** at ~100 Hz - both leader and follower joint positions
  and velocities are saved to `robot_data.npz`. Robot timestamps are recorded
  via the reference camera's clock:
  - **ZED cameras** use `sl.TIME_REFERENCE.IMAGE`, which returns the host
    wall-clock time at the moment the frame was captured. This is on the same
    clock as `time.time_ns()` and the frame timestamps in the SVO2 file.
    No correction is needed at conversion time.
  - **RealSense cameras** attempt to use `global_time_enabled` to stamp frames
    with host wall-clock time. Because support varies across D4xx firmware
    versions, Raiden also measures the offset between the first frame's
    hardware timestamp and `time.time_ns()` at recording start and stores it
    in `metadata.json` as `realsense_clock_offsets`. The converter applies this
    offset automatically as a fallback for older firmware.

Each episode lands in its own numbered folder under `data/raw/<task>/`
([Data layout](data.md)).

## Single-arm vs bimanual

Pass `--arms single` to record with the left arm only:

```bash
rd record --arms single
```

In single-arm mode the active arm is always named **left** for consistency.
All poses and extrinsics are expressed in the **left-arm base frame** - this
convention applies in both bimanual and single-arm setups.

## Output layout

```
data/raw/<task>/0000/            # one numbered folder per episode
    metadata.json                # task, teacher, status, station, control, gripper, camera config, fps
    robot_data.npz               # joint positions and velocities for all arms
    calibration_results.json     # copy of the calibration in force
    cameras/
        scene_camera.svo2
        left_wrist_camera.svo2
        right_wrist_camera.svo2
    tactile/                     # only with tactile sensors (see Tactile sensors)
        left_gripper_left/
            tactile.npz
            manifest.json
            take.json
```

### `robot_data.npz` keys

Each robot arm contributes keys of the form `<arm>_<field>`, e.g.:

| Key | Shape | Description |
|---|---|---|
| `timestamps` | `(N,)` int64 | Nanosecond timestamps, on the same clock as the cameras' capture times. |
| `follower_<r,l>_joint_pos`, `_joint_vel`, `_joint_eff` | `(N, 6)` | Follower arm joints: position (rad), velocity (rad/s), effort. |
| `follower_<r,l>_gripper_pos`, `_gripper_vel`, `_gripper_eff` | `(N, 1)` | Follower gripper. |
| `follower_<r,l>_joint_pos_7d` | `(N, 7)` float32 | Arm joints and gripper, measured. |
| `follower_<r,l>_joint_cmd` | `(N, 7)` float32 | Arm joints and gripper, commanded (`rd convert` stores it as `action`). |
| `leader_<r,l>_joint_pos`, `_joint_vel`, `_joint_eff` | `(N, 6)` | Leader arms, with leader-arm control only. |

## Usage

```bash
# Leader-follower control (default)
rd record

# SpaceMouse EE-velocity control (paths loaded from ~/.config/raiden/spacemouse.json)
rd record --control spacemouse

# Single arm with SpaceMouse
rd record --control spacemouse --arms single

# VR hand controllers (a Meta Quest by default; see Controllers)
rd record --control vr

# Upload to S3 after each episode
rd record --s3-bucket my-robot-data --s3-prefix demonstrations

# Store data in a custom root directory (default: ./data)
rd record --data-dir /mnt/storage/robot_data

# Record without the tactile sensors, even when tactile.json exists
rd record --no-tactile

# Show every tactile pad live while recording
rd record --tactile-preview
```

Episodes are written to `<data-dir>/raw/<task_name>/`.

With [tactile sensors](tactile/index.md) set up, `rd record` starts them with the
cameras and records them in every episode.

During the session, start, stop and mark takes with the controller's buttons or
the foot pedals ([Controls while recording](controllers/index.md#controls-while-recording));
press **q** between takes to end the session. While an episode is recording,
the left pedal and **Ctrl-C** are the [soft e-stop](safety.md#soft-e-stop): the
arms hold for 5 s, return home and the session ends with the episode saved as
incomplete. Do not hold a trigger fully depressed: it drives the gripper to its
hard stop ([Safety](safety.md#gripper-control)).

## Marking demonstrations

At the end of each episode, mark it as success or failure with the controller's
buttons, the foot pedals, or **Enter** (success) / **f** (failure) at the prompt (see
[Controls while recording](controllers/index.md#controls-while-recording)). Only
successful demonstrations are included when you run `rd convert`. If no mark is given
within 30 seconds, the status stays `pending`. You can correct it later in the
[console](console.md).

After recording, convert the raw camera files with [rd convert](conversion.md).

## Uploading to S3

Set an S3 bucket to automatically upload each episode to S3 immediately
after it is saved — either via `--s3-bucket` or the `RAIDEN_S3_BUCKET`
environment variable (set once per station; see below):

```bash
rd record --s3-bucket my-robot-data    # explicit
rd record                              # uses RAIDEN_S3_BUCKET if set
```

The local `data/raw/` tree is mirrored on S3 **stage-first** under one base prefix.
Recordings go under the `raw` stage:

```
<prefix>/raw/<task>/<station>_<timestamp>/<file>
```

The S3 folder is named from the recording's own metadata — the **station
(machine) name** plus the recording timestamp — rather than the local episode
counter (`0000`, `0001`, …). Local counters are per-machine, so naming the S3
folder after them would make two stations recording the same task overwrite
each other; `<station>_<timestamp>` is unique across machines. For example:

```
demonstrations/raw/pick_purrito/russet_2026-03-12T22-00-00.123456/metadata.json
demonstrations/raw/pick_purrito/russet_2026-03-12T22-00-00.123456/robot_data.npz
demonstrations/raw/pick_purrito/russet_2026-03-12T22-00-00.123456/cameras/scene_camera.svo2
```

The base prefix defaults to `demonstrations`. Override it with `--s3-prefix`,
or set it (and the bucket) once via environment variables:

```bash
export RAIDEN_S3_BUCKET=s3://my-robot-data/demonstrations  # bucket + base
# or set them separately:
export RAIDEN_S3_BUCKET=my-robot-data
export RAIDEN_S3_BASE_PREFIX=demonstrations
```

Each recording's `metadata.json` also logs the teacher, status, station,
control method, [gripper](assembly.md#grippers) and camera config, so a
recording on S3 is self-describing and can be discovered
and re-imported on any machine (see the [console](console.md) **Sync S3**
action). To upload recordings you already have locally rather than at record
time, use [`rd upload`](#uploading-existing-recordings).

**Credentials** — Raiden uses the standard AWS credential chain via `boto3`.
Configure credentials with any of the usual methods before recording:

```bash
# Option A — environment variables
export AWS_ACCESS_KEY_ID=...
export AWS_SECRET_ACCESS_KEY=...
export AWS_DEFAULT_REGION=us-east-1

# Option B — AWS CLI profile
aws configure
```

### Uploading existing recordings

If you recorded without an S3 bucket configured, upload the local recordings later with
`rd upload`. It mirrors `<data-dir>/raw/` to the same stage-first layout as
record-time uploads, skips files already on S3 (so it resumes cheaply), and
tags each matching demonstration's S3 location in the database:

```bash
rd upload                               # uses RAIDEN_S3_BUCKET
rd upload --bucket my-robot-data        # or pass the bucket explicitly
rd upload --data-dir /path/to/data      # upload from a different data root
```

| Option | Default | Description |
|---|---|---|
| `--data-dir` | `data` | Root data directory; uploads from `<data-dir>/raw/<task>/` |
| `--bucket` | `RAIDEN_S3_BUCKET` | S3 bucket (accepts an `s3://bucket/base` URI) |
| `--prefix` | `RAIDEN_S3_BASE_PREFIX` | S3 base prefix (`demonstrations` if unset) |

## RealSense bag file size

> **Warning:** RealSense `.bag` files are large. A 10-second recording at 30 fps (640×480 BGR8 color + 640×480 depth) typically produces **~500 MB–1 GB per camera**. For longer demonstrations or setups with multiple RealSense cameras, disk space can fill up quickly.
>
> **Mitigations:**
>
> - Reduce recording duration where possible.
> - Ensure the recording disk has sufficient free space before starting a session.
