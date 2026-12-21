# Data layout

One `data/` root holds the raw recordings. Set it with `--data-dir` on `rd record`,
`rd convert` and `rd upload` (default `./data`). `rd convert` writes a LeRobot dataset wherever
`--out` points ([Dataset format](dataset_format.md)).

```
data/
  raw/<task>/0000/                    # rd record: one numbered folder per episode
    metadata.json                     # task, teacher, status, station, control, gripper, camera config
    robot_data.npz                    # joints at ~100 Hz with wall-clock timestamps
    calibration_results.json          # copy of the calibration in force
    cameras/<camera>.svo2 | .bag      # raw stereo streams: ZED | RealSense
<dataset>/                            # rd convert --out <dataset>: a LeRobot v3.0 (or v2.1) repo
  meta/  data/  videos/  meta/raiden/  README.md
```

Episode folders are counters per machine (`0000`, `0001`, …). The per-file
details are on [Recording](recording.md#output-layout) and [Dataset format](dataset_format.md).

## S3 mirror

With a bucket set (`--s3-bucket` or `RAIDEN_S3_BUCKET`), the same tree is
mirrored stage-first under one base prefix (`demonstrations` by default, or
`RAIDEN_S3_BASE_PREFIX`):

```
s3://<bucket>/<base>/raw/<task>/<station>_<timestamp>/…      # rd record, rd upload
```

Raw episodes are named after the recording station and timestamp rather than
the local counter, so two stations recording the same task never collide. The
[console](console.md#sync-from-s3) discovers and imports episodes from the
mirror; simulated episodes go under `<base>/sim/`.

--8<-- "assets/fig/data_mirror.svg"

*The raw recordings locally and on S3, and the commands that move them.*

## Conventions

| | |
|---|---|
| World frame | The left-arm base. In single-arm mode the one arm is the left arm. |
| Extrinsics | `T_world←cam`, 4×4, per frame (`observation.extrinsics.<cam>`); scene cameras are static, wrist cameras come from forward kinematics and the hand-eye calibration |
| Intrinsics | 3×3 pinhole `K` per camera, principal point adjusted for the upside-down right wrist camera |
| Depth | computed from the ZED cameras' rectified pairs ([recipe](dataset_format.md#depth-from-the-stereo-pairs)); `uint16` millimetres, 0 means no data |
| Timestamps | `int64` nanoseconds, Unix wall clock, shared by cameras and `robot_data.npz` |
| Joints (14) | `[left arm (6), left gripper (1), right arm (6), right gripper (1)]`, radians; gripper 1 = open, 0 = closed (`observation.state`, measured; `action`, commanded) |
| EE poses (24) | `[l_xyz (3), l_rot (9), r_xyz (3), r_rot (9)]`, rotation as a row-major 3×3 matrix, both arms in the world (left-arm base) frame (`observation.ee_pose` from the measured joints, `action.ee_pose` from the commands) |
| End effector | The grasp site: on the gripper axis, 134.7 mm out from the flange, between the jaws, with either [gripper](assembly.md#grippers); 13.6 mm behind the Fin-ray fingertips (figure below) |
| Right wrist camera | Mounted upside down; images are rotated 180° at conversion and the hand-eye `E` is in the raw image frame |

--8<-- "assets/fig/tcp.svg"

*The end-effector point. The flange is the seam between the wrist and the gripper housing; the grasp site is
134.7 mm out along the gripper axis, between the jaws. It is i2rt's grasp site at the pinned i2rt commit; i2rt's main
branch has since moved it, which Raiden does not follow.*
