# Raiden

<link rel="stylesheet" href="https://cdn.plyr.io/3.7.8/plyr.css">
<video id="teaser" playsinline controls poster="assets/teaser_poster.webp">
  <source src="assets/teaser.mp4" type="video/mp4">
</video>
<script src="https://cdn.plyr.io/3.7.8/plyr.js"></script>
<script>new Plyr('#teaser');</script>

Raiden is the toolkit behind TRI's YAM stations: the hardware and its
calibration, teleoperated recording with synchronized cameras, policy-ready
datasets, policy evaluation on the station, and a simulated twin that runs the
same commands.

[Build a station :material-arrow-right:](guide/hardware.md){ .md-button .md-button--primary }
[Use the simulation :material-arrow-right:](sim/index.md#install){ .md-button .md-button--primary .md-button--sim }
[Project site](https://raiden.tri.global/){ .md-button }

## Features

- **[Flexible control](guide/controllers/index.md)** - leader-follower teleoperation
  with YAM leader arms, SpaceMouse end-effector control or VR
  controllers, in bimanual or single-arm configurations.
- **[Manipulability-aware IK](guide/controllers/spacemouse.md)** - uses
  [PyRoki](https://github.com/chungmin99/pyroki) and [J-PARSE](https://jparse-manip.github.io/)
  for smooth and singularity-aware control.
- **[Automated extrinsic calibration](guide/calibration.md)** - FidEx: every camera's
  extrinsics from the printed boards on the arm bases in one non-interactive run,
  re-checked at every session; ChArUco hand-eye as the alternative.
- **[Heterogeneous cameras](guide/assembly.md#cameras)** - mix ZED and Intel RealSense
  cameras freely in a single session, across scene and wrist roles.
- **[Multiple depth backends](guide/depth.md)** - RealSense active IR stereo, ZED SDK
  stereo, [Fast Foundation Stereo](https://github.com/NVlabs/Fast-FoundationStereo), and
  [TRI Stereo](https://sites.google.com/view/stereoformobilemanipulation) for
  high-quality depth tailored to manipulation scenes.
- **[Metadata console](guide/console.md)** - a terminal UI for reviewing demonstrations,
  correcting success/failure labels, and managing tasks and teachers.
- **[Policy-ready output](guide/conversion.md)** - converts recordings to a
  [LeRobot](https://github.com/huggingface/lerobot) dataset (v3.0, or v2.1 for openpi):
  synchronized frames, the ZED cameras as rectified stereo pairs, per-frame camera and
  end-effector poses and interpolated joints, with calibration and provenance alongside.
- **[Policy evaluation](guide/serve.md)** - a policy server that streams observations to
  a policy over the chiral protocol and executes its actions with a joint-step limit
  and the soft e-stop.
- **[Simulation](sim/index.md)** - raiden-sim, a MuJoCo twin of the station: add `--sim`
  to any command.

## Roadmap

Coming next:

- **GELLO controller support** - Dynamixel GELLO arms as a controller for teleoperation and recording.
- **Tactile sim support** - tactile sensing on the simulated station's grippers.
- **Code for real and sim evals** - the evaluation code behind the benchmark, for the stations and the simulator.

## Acknowledgments

Raiden builds on [PyRoki](https://github.com/chungmin99/pyroki) and
[J-PARSE](https://jparse-manip.github.io/) for inverse kinematics, the
[ZED SDK](https://www.stereolabs.com/developers/),
[TRI Stereo Depth](https://sites.google.com/view/stereoformobilemanipulation) and
[Fast Foundation Stereo](https://github.com/NVlabs/Fast-FoundationStereo) for
depth, [chiral](https://github.com/TRI-ML/chiral) for the policy protocol,
[MuJoCo](https://mujoco.org) for the simulator,
[Fiducial Exoskeletons](https://cameronosmith.github.io/fiducial_exoskeleton/)
for calibration, and [OpenTac](https://opentac.github.io/) for the tactile sensors.

## Disclaimer

Raiden is research software provided as-is, without warranty. Operating robot
arms carries physical risk; the authors and Toyota Research Institute accept no
liability for damage or injury. Read [Safety](guide/safety.md) before running
the arms.

## Citation

If you use Raiden 2.0 in your work, please cite us:

```bibtex
@misc{raiden_2026,
  title  = {Raiden: Multi-Modal Data Collection and Digital-Twin Policy Evaluation for Bimanual {YAMs}},
  author = {{Toyota Research Institute}},
  year   = {2026}
}
```
