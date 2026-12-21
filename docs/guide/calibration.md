# Camera calibration

## Overview

Raiden calibrates every camera in `~/.config/raiden/camera.json` - the scene and [ego](assembly.md#cameras) cameras to the robot base
(`T_camera→base`) and each wrist camera to its gripper (`T_camera→gripper`) - and writes the result to
`~/.config/raiden/calibration_results.json`. This page is the default method, **FidEx**: fiducial boards fixed to the
arm bases, solved by a non-interactive `rd calibrate`. A rig without base boards uses the
[ChArUco hand-eye flow](calibration_charuco.md) instead. The [simulated station](../sim/index.md) needs none of this:
its cameras are calibrated exactly by construction.

<video controls loop autoplay muted playsinline poster="../../assets/fidex_sim.webp" style="width:100%">
  <source src="../../assets/fidex_sim.mp4" type="video/mp4">
</video>

*FidEx on the simulated station (the raiden-sim twin of a YAM station). **1 · Scene + ego**: with the arms at home,
the scene and ego cameras detect the base boards' markers and move from their CAD-nominal poses (amber) to the solved
ones (green). **2 · Wrists** (`--update-wrists`): the arms go to their calibration poses, each wrist camera sees its own
arm's board, and its hand-eye is solved. The detections are FidEx's own, run on the rendered frames; the moves are sped
up.*

## FidEx calibration

Each arm's base carries a **v3 base board**: a bracket that hooks over the base plate, located by two pins, with a 3 × 3
grid of 6 × 6 ArUco markers on it (IDs 217-225 on the right arm's board, 226-234 on the left arm's, so one detection
tells the arms apart). Because the boards sit at a known pose on each base, a camera that sees them is solved directly
to the arm bases: every scene and ego camera gets its extrinsics, and the two bases give the bimanual transform.

FidEx is the calibration half of [Fiducial Exoskeletons](https://cameronosmith.github.io/fiducial_exoskeleton/)
(Smith, Van Hoorick, Guizilini and Wang, [arXiv:2601.08034](https://arxiv.org/abs/2601.08034)): fiducial markers on
3D-printed mounts fixed to the robot, located in the image and solved jointly for the camera and the robot's pose.
Raiden keeps the base boards and their solver and leaves the per-link exoskeleton out. If you use this calibration in
your work, please cite the paper:

```bibtex
@article{smith2026fiducial,
  title   = {Fiducial Exoskeletons: Image-Centric Robot State Estimation},
  author  = {Smith, Cameron and Van Hoorick, Basile and Guizilini, Vitor and Wang, Yue},
  journal = {arXiv preprint arXiv:2601.08034},
  year    = {2026}
}
```

### Step 1 - Mount the base boards

![The boards on the arm bases, arms at the home pose: hooked over the inner end of each base plate (top); one lifted off, its two pins and the plate's hole and slot marked in red (bottom)](../assets/base_boards_mounted.webp#only-light)
![The boards on the arm bases, arms at the home pose: hooked over the inner end of each base plate (top); one lifted off, its two pins and the plate's hole and slot marked in red (bottom)](../assets/base_boards_mounted_dark.webp#only-dark)

Each board is a bracket that hooks over the inner end of its arm's base plate, located by two 5.5 mm pins in the
plate's round hole and slot, with a square insert that carries the 3 × 3 marker grid. The left board is the mirror image
of the right one. Print them in matte PLA in two colours - the body and the white cells of the grid in white, the
black cells in black - so no paper marker sheet is needed. Lay each board flat on the build plate with the marker face
up, and enable **supports** and a **prime tower**. The three parts in each 3MF are positioned so that the marker layer
sits flush in the insert's pocket; the pattern and its orientation on the bracket are the stations'.

| Board | Multi-colour print | Parts as STL |
|---|---|---|
| Left (arm 2, marker IDs 226-234) | [yam_base_board_v3_left.3mf](../assets/yam_base_board_v3_left.3mf) | [body](../assets/yam_base_board_v3_left_body.stl) · [white cells](../assets/yam_base_board_v3_left_markers_white.stl) · [black cells](../assets/yam_base_board_v3_left_markers_black.stl) |
| Right (arm 1, marker IDs 217-225) | [yam_base_board_v3_right.3mf](../assets/yam_base_board_v3_right.3mf) | [body](../assets/yam_base_board_v3_right_body.stl) · [white cells](../assets/yam_base_board_v3_right_markers_white.stl) · [black cells](../assets/yam_base_board_v3_right_markers_black.stl) |

<div style="display: flex; gap: 1rem; align-items: flex-start;">
  <img src="../../assets/bambu_boards.webp" alt="Both boards on the build plate in Bambu Studio, lying flat with the marker face up, with the prime tower" style="width: 55%; object-fit: contain;">
</div>

*Both boards on the build plate: flat, marker face up, with the prime tower for the colour changes.*

The files are in millimetres with the marker face up. The same boards ship in the `raiden` package
(`raiden/robot_models/base_board_v3/`), where the viewers' overlay draws them exactly where the calibration solves
the markers.

Hook each board over the inner end of its arm's base plate, between the two arms, and lower it straight down so that
its two pins enter the plate's round hole and slot (red in the figure). Seated, the marker grid lies flat and level with
the plate.

### Step 2 - Run calibration

```bash
rd calibrate
```

The run is non-interactive and safe by construction: nothing heavy runs while a motor chain is live. The arms move to
the capture pose(s), the cameras grab raw frames, the arms return home and release torque, and only then are the boards
detected and the poses solved. Every camera whose `role` is `"scene"` (the fixed scene camera and the ego camera) is
calibrated from a burst of frames at home, pooled across frames for a stable solve. The wrist hand-eyes in the file are
kept as they are; see below for re-solving them.

| Option | Default | |
|---|---|---|
| `--method` | `fidex` | or `handeye` |
| `--resolution` | `HD1080` | ZED mode for board detection; boards do not decode at HD720 from scene distance |
| `--update-wrists` | off | also re-solve the wrist hand-eyes (below) |
| `--update-reference` | off | bless this run as the camera-placement reference |
| `--no-auto-discover-scene-cams` | | calibrate only `--scene-cam-name` instead of every `role: "scene"` camera |

Results go to `--output-file` (`calibration_results.json`); the camera roster comes from `--camera-config-file`
(`camera.json`), both in `~/.config/raiden/`. The distance between the two arm bases is not a setting: it is measured,
since both boards are solved in the same camera and give the bimanual transform. On a station built to the
[reference spacing](assembly.md#arms) it comes out near 590 mm.

The first calibration on a rig is blessed as the camera-placement **reference**
(`~/.config/raiden/rig_config/calibration_reference.json`). Every later run is compared with it: a camera 10 cm or 10°
off the reference blocks recording until it is put back with [`rd align`](assembly.md#cameras) or, if the move was deliberate,
the calibration is rerun with `--update-reference`.

### Wrist cameras

The wrist mounts do not move between sessions, so the wrist hand-eyes are solved once and then kept. After remounting a
wrist camera, record one or more arm poses in which each wrist camera sees its own arm's base board, then re-solve:

```bash
rd record_calibration_poses --target fidex     # press R at each pose; one pose per arm is enough, more are solved together
rd calibrate --update-wrists
```

The poses go to `~/.config/raiden/rig_config/fidex_calibration_poses.json`, overriding the default that ships with
Raiden (`rig_config/fidex_calibration_poses.json`). With a single pose the hand-eye is a one-shot solve; with several,
all poses' sightings of the board are solved together.

### Checking the station

[`rd align`](assembly.md#cameras) doubles as a quick health check before a session; `--pick` compares with an
episode's calibration snapshot instead of the reference.

For a live end-to-end check, `rd teleop --visualize` outlines the arms, wrist cameras and base boards in every camera
view from the calibration, so a misplaced camera or arm shows at a glance.

![Both arms with their wrist cameras on their v3 base boards](../assets/robot_overlay_boards.webp#only-light)
![Both arms with their wrist cameras on their v3 base boards](../assets/robot_overlay_boards_dark.webp#only-dark)

*The model the overlay draws: i2rt's YAM and gripper, the jaws, each arm's wrist camera and mount, and the base
boards.*

`rd record` also re-solves the scene and ego cameras from the boards at the start of every session (FidEx only; a few seconds,
no robots involved); the wrist hand-eyes are preserved, and if the boards are not visible the existing calibration
stays in place.

## Output

`~/.config/raiden/calibration_results.json` contains one entry per camera:

```json
{
  "version": "1.0",
  "timestamp": "2026-03-12T22:00:00.000000",
  "coordinate_frame": "left_arm_base",
  "cameras": {
    "left_wrist_camera": {
      "type": "hand_eye",
      "serial_number": 16522755,
      "intrinsics": {
        "camera_matrix": [[526.7, 0, 319.4], [0, 526.7, 178.5], [0, 0, 1]],
        "distortion_coeffs": [-0.041, 0.013, 0.0, 0.0, 0.0],
        "image_size": [672, 376],
        "source": "zed_sdk_factory_calibration"
      },
      "num_poses_used": 8,
      "hand_eye_calibration": {
        "success": true,
        "rotation_matrix": [[0.999, -0.012, 0.008], [0.012, 0.999, -0.003], [-0.008, 0.003, 0.999]],
        "translation_vector": [0.012, -0.034, 0.061],
        "rotation_vector": [-0.003, 0.008, 0.012],
        "method": "Tsai"
      }
    },
    "scene_camera": {
      "type": "scene",
      "serial_number": 37038161,
      "intrinsics": {
        "camera_matrix": [[700.1, 0, 659.8], [0, 700.1, 371.2], [0, 0, 1]],
        "distortion_coeffs": [-0.052, 0.021, 0.0, 0.0, 0.0],
        "image_size": [1280, 720],
        "source": "zed_sdk_factory_calibration"
      },
      "num_poses_used": 8
    }
  },
  "bimanual_transform": {
    "right_base_to_left_base": [[1, 0, 0, -0.612], [0, 1, 0, 0.0], [0, 0, 1, 0.0], [0, 0, 0, 1]],
    "computed_from_calibration": true,
    "description": "Transform from right arm base frame to left arm base frame"
  }
}
```

### Wrist hand-eye fields

`hand_eye_calibration` holds `E`, the wrist camera pose in that arm's `grasp_site` frame. Raiden places the camera at
`FK(q) · E`, where `q` is the arm's measured joints and `FK` is Raiden's own chain (i2rt `yam` + `linear_4310`,
`raiden._xml_paths.get_yam_4310_linear_xml_path`). For the right wrist camera, `E` is in the raw, upside-down image
frame. The policy server and the converter apply the 180° flip after that.

| Field | Meaning |
|---|---|
| `rotation_matrix`, `translation_vector` | `E`: camera in `<arm>_grasp_site` |
| `reference_frame` | `"<arm>_grasp_site"` |
| `frame`, `frame_check` | Base-frame stamp written by `raiden.calibration.base_frame.stamp()`. `frame_check` digests `E` only. |
| `joint_offsets_rad` *(optional)* | Encoder zero offsets `dq` for joints 1-6, in radians, fitted together with `E`. Joint 6 is 0, because a joint-6 offset is a roll of `E`. When present, the camera is at `FK(q + dq) · E`. |
| `fk_model` *(optional)* | The chain `E` and `dq` were fitted on: `"i2rt_yam_linear_4310"` (Raiden's FK) or `"raiden_sim_yam_pro_finray"`. It is required when `joint_offsets_rad` is set. Raiden refuses any other chain than its own: the server and the converter raise, and the live viewer leaves that wrist camera out. |
| `joint_offsets_check` *(optional)* | Digest of `E` and `dq`, written by `set_joint_offsets`. If `E` is later changed in place by code that doesn't know about `dq`, the check no longer matches. The offsets are then ignored, with a warning, and the camera falls back to `FK(q) · E`. |

```json
"hand_eye_calibration": {
  "success": true,
  "rotation_matrix": [[...], [...], [...]],
  "translation_vector": [-0.13, -0.003, -0.114],
  "reference_frame": "right_grasp_site",
  "frame": "i2rt_base_bottom",
  "frame_check": "…",
  "joint_offsets_rad": [0.0026, 0.0171, -0.0339, 0.0246, 0.0175, 0.0],
  "fk_model": "i2rt_yam_linear_4310",
  "joint_offsets_check": "…"
}
```

The offsets apply only to wrist camera poses:

- the policy server's per-step wrist extrinsics;
- `rd convert`'s per-frame `observation.extrinsics.<cam>`, and so `rd visualize`;
- the live viewer during teleop, record and serve.

The recorded and commanded joints stay as measured, and so do the EE-pose proprio, the actions derived from them, IK,
and the arm meshes and contours the viewers draw. Files without these fields behave exactly as before.

Write the fields with `raiden.calibration.joint_offsets.set_joint_offsets(he, dq)` after putting the fitted `E` into
`he`, then call `base_frame.stamp(cal)`. Every calibration writer in Raiden replaces the whole `hand_eye_calibration`
record: fidex, the ChArUco runner, and `wrist_multipose --write`. So a re-fit without offsets also drops the old `dq`.
`base_frame.to_runtime()` copies keys it does not know unchanged. When it re-derives a legacy-frame hand-eye that has
offsets, it uses `FK(q + dq)` at the capture pose and re-seals the check.

