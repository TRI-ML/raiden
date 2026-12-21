# API Reference

## Architecture overview

Raiden is structured as a pipeline of loosely coupled modules. Data flows from
hardware through recording and conversion into a flat, policy-ready dataset.

--8<-- "assets/fig/architecture.svg"

*Modules and the data they hand on. Dashed boxes are hardware and files, solid boxes are Raiden modules.*

---

## Modules

### [`CameraConfig`](camera_config.md)
Loads `~/.config/raiden/camera.json` and maps semantic camera names (e.g.
`left_wrist`) to hardware serial numbers, camera types (`zed` / `realsense`),
and roles (`scene` / `left_wrist` / `right_wrist`). Both ZED and RealSense
cameras can be freely mixed in a single session.

### [`Camera`](cameras.md)
Thin wrappers around the ZED SDK (`ZedCamera`) and the Intel RealSense SDK
(`RealSenseCamera`). Both expose a uniform interface: `open()`, `grab()` →
`(rgb, depth)`, `intrinsics`, `close()`. Depth is returned as `uint16`
millimetres. ZED cameras additionally support SVO2 recording and playback.

### `RobotController`
Manages YAM follower and leader arms over CAN via i2rt. In SpaceMouse and VR
modes it runs a real-time IK loop using **PyRoki** and **J-Parse** to convert
end-effector velocity commands (SpaceMouse) or clutched hand-controller poses
(VR) into joint targets, with manipulability-aware damping near singularities.
Handles bimanual and single-arm configurations, e-stop integration, and
optional foot-pedal control.

### [`Recorder`](recorder.md)
Orchestrates a full recording session: opens cameras once and keeps them alive
across episodes, spawns per-episode threads for teleoperation, camera capture
(`30 Hz`), and robot joint logging (`~100 Hz`). Writes SVO2/bag files and
`robot_data.npz` to `data/raw/`.

### [`Converter`](converter.md)
Offline step (`rd convert`): raw SVO2/bag recordings to a LeRobot v3.0 (or v2.1) dataset. Decodes
every camera once (both eyes of the ZED cameras), puts the frames on the reference camera's
capture times, encodes AV1, samples the robot log at the frame times (joints, commands, EE and
camera poses) and writes Raiden's extras and the dataset card
([Convert](../guide/conversion.md), [Dataset format](../guide/dataset_format.md)).

### [`Visualizer`](visualizer.md)
`rd visualize` streams an episode of a converted dataset into a [Rerun](https://rerun.io)
viewer: every camera's video at its pose, the EE trajectories, the joints and commands and the
robot model; `LiveVisualizer` does the same live during teleop, replay and serve.

### [`Calibration`](calibration.md)
`rd calibrate`: FidEx base-board calibration of every camera, or ChArUco
hand-eye for wrist cameras and static extrinsics for scene cameras. Writes `~/.config/raiden/calibration_results.json` with
`T_cam2ee` per wrist camera and `T_base2cam` for scene cameras, plus a
`bimanual_transform` mapping the right-arm base into the left-arm base frame.

### `raiden.depth`
The learned depth backends: `FFSDepthPredictor` / `FFSTrtDepthPredictor`
(Fast Foundation Stereo in PyTorch or TensorRT) and TRI Stereo (ONNX Runtime
or TensorRT). The policy server and the dataset's depth recipe pick the fastest one present.

---

## Data conventions

Frames, layouts and units are listed once on [Data layout](../guide/data.md#conventions).
