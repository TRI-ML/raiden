# Changelog

## 2.0.0

The first public release since 1.x (public `main` at `2353b10`).

### Added

- **Hardware backends.** Station code asks a `HardwareBackend` for its arms and
  cameras, so every `rd` command also runs on a simulated station with `--sim`
  ([raiden-sim](https://github.com/TRI-ML/raiden-sim)).
- **Controllers** under `raiden/control/`, chosen with `--control`: YAM leader arms,
  SpaceMouse, passive GELLO arms (`gello` extra), Meta Quest VR (`quest` extra)
  and, on a simulated station, mouse gizmos (`viser`).
- **Calibration:** fidex is the default method; one fused base frame; multi-pose
  wrist hand-eye with encoder zero offsets; v3 base boards; a reference camera
  placement that recording checks against; `rd align` for the arm spacing and
  cameras; RealSense wrist cameras and single-arm rigs (`--arms single`) in fidex.
- **LeRobot datasets.** `rd convert` writes LeRobot v3.0 (default) or v2.1
  (`--format v2.1`), with Raiden's per-episode extras in `meta/raiden/`;
  `rd visualize` and `rd replay --source lerobot` read them.
- **Tactile sensing** with OpenTac boards (`opentac` extra): recorded with each
  episode and converted with it.
- **Live visualization** during `teleop`, `record`, `replay` and `serve`
  (`--visualize`; `--3d` for the full scene).
- **Metadata console** (`rd console`) with filters, keyboard labelling and a
  project theme.
- **Optional S3 sync**: `rd upload` and automatic upload after each episode when
  `RAIDEN_S3_BUCKET` is set; per-episode `manifest.json` as the completion marker.
- **Depth:** `tri_stereo_filtered` stereo method (TRI Stereo's sparse output).
- **Cameras:** selectable SVO2 compression, including lossless.
- **`rd serve --control-hz`**; the joint action layout is reported correctly;
  `--record-dir` also records the served rollouts in the `rd record` layout.
- Printing instructions for the base boards and the wrist camera mount.
- Robot model files resolved by name (`raiden.robot_models`); Fin-Ray fingers,
  wrist cameras and base boards drawn in the viewers.

### Changed

- Rig configuration files in the repo are read-only defaults; user edits go to
  `~/.config/raiden/rig_config/`.
- `chiral` is installed over https at a pinned commit.
- Depth and disparity are resized with nearest-neighbour only.

### Fixed

- The SpaceMouse gripper no longer releases a held object.
- Console: Prev/Next on the Tasks tab no longer crashes; the cursor and scroll
  position survive refreshes.
- A fresh `uv sync` no longer fails building `ruckig` (build constraint on
  `scikit-build-core`).
- TRI Stereo weights that are still Git LFS pointer files count as missing, with
  an error that says how to get them (`git lfs pull` or `RAIDEN_TRI_STEREO_DIR`).

### Removed

- The long Fin-Ray finger (untested); the short finger is the supported one.
