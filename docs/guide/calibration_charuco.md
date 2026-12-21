# ChArUco hand-eye calibration

The alternative to the default [FidEx calibration](calibration.md), selected with `--method handeye`.

!!! note "No session check without boards"
    The per-session re-solve of the scene and ego cameras at the start of `rd record`, and the camera-placement
    reference that `rd align` checks against, both read the base boards. A rig calibrated with ChArUco has
    neither: recalibrate when a camera is moved. It calibrates all cameras in one run from a hand-held ChArUco board
and a set of recorded robot poses:

- **Hand-eye calibration** (wrist cameras) - the rigid transform from the camera frame to the gripper frame
  (`T_camera→gripper`).
- **Scene camera calibration** - the transform from the camera frame to the robot base frame (`T_camera→base`).

<video controls loop autoplay muted playsinline poster="../../assets/charuco_sim.webp" style="width:100%">
  <source src="../../assets/charuco_sim.mp4" type="video/mp4">
</video>

*The run on the simulated station (the raiden-sim twin of a YAM station), with a 9 × 9 board on the table.
**1 · Recorded poses**: both arms visit the five poses that ship in `rig_config/handeye_calibration_poses.json`, and
at each one the wrist, scene and ego cameras find the board's corners and markers (Raiden's ChArUco detector, run on
the rendered frames). **2 · Solve**: the wrist cameras move from their CAD mounts to the hand-eye solve
(`cv2.calibrateHandEye`, Tsai), then the scene and ego cameras (every `role: "scene"` camera) to their poses through
the board. The moves are sped up.*

## Step 1 - Print a ChArUco board

Print a ChArUco board and mount it rigidly (e.g. on a flat aluminium plate).
For best results, consider an industry-grade printed target from
[calib.io](https://calib.io/products/charuco-targets). These are manufactured
on dimensionally stable material and give lower reprojection errors than
paper prints.

## Step 2 - Record calibration poses

Move the robot to a series of diverse poses while the board is visible. At
least **5 poses** are required; 7–10 is recommended for good coverage.

```bash
rd record_calibration_poses --target handeye
```

A live Rerun viewer opens automatically in your browser so you can verify that
the board is visible from all cameras before recording each pose. The URL and
an SSH tunnel command are printed to the terminal:

```
Rerun viewer:    http://localhost:9877?url=...
SSH tunnel:      ssh -L 9877:localhost:9877 -L 9878:localhost:9878 <host>
```

Images are refreshed at **1 Hz**. The right wrist camera image is
automatically rotated 180° to correct for its upside-down mounting.

Keyboard controls:

- **R** - record current pose
- **D** - delete last recorded pose
- **L** - list all recorded poses
- **Q** - quit (saves if enough poses recorded)

Poses are saved to `~/.config/raiden/rig_config/handeye_calibration_poses.json`.

## Step 3 - Run calibration

```bash
rd calibrate --method handeye
```

If your board has different dimensions or a different dictionary, pass them here:

```bash
rd calibrate --method handeye \
    --squares-x 9 \
    --squares-y 9 \
    --square-length 0.03 \
    --marker-length 0.023 \
    --dictionary DICT_6X6_250
```

| Parameter | Default | Description |
|---|---|---|
| `--squares-x` | `9` | Number of squares along X |
| `--squares-y` | `9` | Number of squares along Y |
| `--square-length` | `0.03` | Checker square side length in metres |
| `--marker-length` | `0.023` | ArUco marker side length in metres |
| `--dictionary` | `DICT_6X6_250` | ArUco dictionary |

Raiden reads `~/.config/raiden/camera.json` and calibrates every camera whose
`role` is `"left_wrist"`, `"right_wrist"`, or `"scene"` automatically - no
explicit camera IDs are required.

The runner will:

1. Load the recorded poses from `~/.config/raiden/rig_config/handeye_calibration_poses.json`
2. Move the robot to each pose
3. Capture frames from all target cameras
4. Detect the ChArUco board in each frame
5. Run hand-eye / scene calibration
6. Save results to `~/.config/raiden/calibration_results.json`
The results file is the same as FidEx's; its layout is described under [Output](calibration.md#output).
