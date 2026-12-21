# Raiden

Raiden is an end-to-end data collection toolkit for YAM robot arms. It covers
the full pipeline from hardware setup to policy-ready datasets: camera
calibration, teleoperation, multi-camera recording, dataset conversion, and
visualization.

**[Documentation](https://tri-ml.github.io/raiden/)** · **[Get started](https://tri-ml.github.io/raiden/guide/)**

**Key features**

- **[Flexible control](https://tri-ml.github.io/raiden/guide/controllers/)** — YAM leader arms, passive GELLO arms, SpaceMouse end-effector control or VR hand controllers, in bimanual or single-arm configurations.
- **Manipulability-aware IK** — uses [PyRoki](https://github.com/chungmin99/pyroki) and [J-Parse](https://jparse-manip.github.io/) for smooth and singularity-aware control.
- **Multiple depth backends** — RealSense active IR stereo, ZED SDK stereo, TRI Stereo, and [Fast Foundation Stereo](https://github.com/NVlabs/Fast-FoundationStereo) for high-quality depth tailored to manipulation scenes.
- **[Tactile sensing](https://tri-ml.github.io/raiden/guide/tactile/)** — [OpenTac](https://opentac.github.io/) tactile skins on the gripper fingers, recorded alongside the cameras and joints.
- **Heterogeneous cameras** — mix ZED and Intel RealSense cameras freely in a single session, across scene and wrist roles.
- **Automated extrinsic calibration** — hand-eye calibration for wrist cameras and static extrinsic estimation for scene cameras via ChArUco boards.
- **Metadata console** — a terminal UI (`rd console`) for reviewing demonstrations, correcting success/failure labels, and managing tasks and teachers.
- **Policy-ready output** — exports synchronized video, camera poses, joint states and commands to LeRobot v3.0 or v2.1 with the `dataset` extra.
- **[Fin-ray gripper support](https://tri-ml.github.io/raiden/guide/hardware/#fin-ray-gripper)** — 3D-printable compliant grippers that conform to object shapes for robust and gentle grasping.

## Installation

**Requirements:** Linux x86_64, [Git LFS](https://git-lfs.com) and
[uv](https://docs.astral.sh/uv/) (uv installs Python 3.11), and about 10 GB of disk.
No GPU or robot is needed to install, run the tests or try it in simulation.

```bash
sudo apt install git-lfs libegl1 && git lfs install
git clone --recurse-submodules https://github.com/TRI-ML/raiden.git && cd raiden
uv sync && uv run rd --help
```

See the **[Installation guide](https://tri-ml.github.io/raiden/guide/installation/)**
for hardware SDKs, depth backends and `rd` as a shell command, and
[CONTRIBUTING.md](CONTRIBUTING.md) to work on Raiden.

## Commands

| Command | Description |
|---|---|
| `rd list_devices` | List all connected cameras, arms, and SpaceMouse devices |
| `rd list_tactile` | List connected tactile sensor boards |
| `rd identify_tactile` | Name each tactile sensor by pressing its pad |
| `rd record_calibration_poses` | Record robot poses for camera calibration |
| `rd calibrate` | Calibrate cameras (hand-eye + scene extrinsics) |
| `rd teleop` | Teleoperate arms without recording |
| `rd record` | Record teleoperation demonstrations |
| `rd replay` | Replay recorded follower arm motion |
| `rd console` | Browse and correct demonstration metadata in a terminal UI |
| `rd convert` | Convert successful recordings to a LeRobot dataset (v3.0, or v2.1 with `--format v2.1`) |
| `rd visualize` | Visualize an episode of a converted dataset with Rerun |
| `rd serve` | Start the policy server for live inference |
| `rd make_ffs_onnx` | Export Fast Foundation Stereo model to ONNX / TensorRT engines |
| `rd make_tri_stereo_engine` | Compile TRI Stereo TensorRT engine from ONNX model |

Run `rd <command> --help` for all options.

### Simulation

Install [raiden-sim](https://github.com/TRI-ML/raiden-sim) and add `--sim` to
`teleop`, `record`, `serve` or `replay` to run the same commands on a
simulated station, without the hardware:

```bash
rd record --sim --sim-task hang_mugs --control spacemouse
```

The station code is unchanged; only the arms and cameras are simulated. See
the [Simulation guide](https://tri-ml.github.io/raiden/sim/).

## Disclaimer

Raiden is research software provided **as-is**, without warranty of any kind. Operating robotic arms involves inherent physical risks. The authors and Toyota Research Institute accept **no liability** for any damage to property, equipment, or persons arising from the use of this software.

## Citation

```bibtex
@misc{raiden2026,
  title  = {{RAIDEN}: A Toolkit for Policy Learning with {YAM} Bimanual Robot Arms},
  author = {Iwase, Shun and Miller, Patrick and Yao, Jonathan and Jatavallabhula, {Krishna Murthy} and Zakharov, Sergey},
  year   = {2026},
}
```
