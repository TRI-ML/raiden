# Simulation
<!-- Copied from TRI-ML/raiden-sim@6196eee4a378 docs/guide/index.md by scripts/sync_sim_docs.py. Edit it in raiden-sim, not here. -->

raiden-sim is a simulated YAM station for Raiden. Add `--sim` to an `rd` command
and Raiden's own controller, teleoperation, recorder, policy server and converter
run unchanged against simulated arms and cameras. It comes with the nine benchmark
tasks and the initial conditions their evaluations ran ([Tasks](tasks.md)), three
renderers: MuJoCo (OpenGL), Filament and Blender ([Rendering](rendering.md)), a live [sim station](station.md), and the
released Raiden models running in sim as they were evaluated
([Policies](policies.md)).

raiden-sim supplies only hardware, through Raiden's
[hardware-backend interface](../api/hardware.md):

| Raiden asks for | Physical station | raiden-sim |
|---|---|---|
| Follower arms | i2rt YAM over CAN | `SimArm`: MuJoCo position actuators driven with the station's PD gains |
| Leader arms | i2rt YAM teaching handles | The same real leaders, when connected |
| Cameras | ZED, RealSense | `SimCamera`: renders of the calibrated four-camera rig |
| Calibration | `rd calibrate` | Exact from the simulated station, or `rd calibrate --sim` on the rendered boards |
| Recorded camera files | `.svo2`, `.bag` | `.simcam`, registered with Raiden's converter |

## Requirements

| | Required | Optional |
|---|---|---|
| OS | Linux x86_64 | — |
| Python and tools | Python 3.11, [uv](https://docs.astral.sh/uv/), git, [Git LFS](https://git-lfs.com) (Raiden needs it) | — |
| Disk | about 8 GB for the environment, plus the asset bundle | — |
| GPU | none: MuJoCo renders the cameras in real time; Filament uses any Vulkan GPU, integrated graphics included | NVIDIA GPU with CUDA for the Gaussian-splat rooms; Blender Cycles runs faster on a GPU |
| Input | none: the mouse drives the arms (`--control viser`) | a 3Dconnexion SpaceMouse, or a station's real leader arms |
| Asset bundle | none: `raiden-sim fetch` downloads the public [TRI-ML/raiden-sim-assets](https://huggingface.co/datasets/TRI-ML/raiden-sim-assets), no Hugging Face account needed | — |

## Install

Python 3.11, from a checkout of raiden-sim:

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -e ".[viewer]"
raiden-sim fetch           # the pinned asset bundle (Hugging Face: TRI-ML/raiden-sim-assets)
raiden-sim blender-setup   # optional: Blender for photorealistic camera images
```

`uv` installs Raiden 2.0 with it. With pip, install Raiden first, and i2rt with
`--no-deps` (see [Reproducibility](reproducibility.md#pinned)).

## Use

```bash
raiden-sim station --task toast_bread        # one live station, page at http://127.0.0.1:8090
rd teleop --sim --control viser              # mouse teleop: drag the gizmos in the 3D view
rd record --sim --control viser --task ToastBread --teacher me   # --control leader with real leader arms
rd serve --sim --action-type joint           # serve the simulated station to a policy
rd convert --out sim-dataset --task ToastBread   # convert needs no --sim
```

With a [sim station](station.md) running, `rd ... --sim` commands attach to it;
without one, each builds its own world (`--sim-task` picks the scene,
`raiden-sim tasks` lists them).

Supported commands: `calibrate`, `teleop`, `record`, `serve`, `replay`,
`convert`, `visualize`, `upload`, `console`; CAN commands are refused with
`--sim`. Simulated data stays apart from real data: the station is named
`sim-<host>`, its configuration and database live in `~/.config/raiden/sim`, and
uploads go to `<base>/sim/raw/...`.

## Options

Simulator options are `--sim-<name> value` pairs anywhere on the line:

| Option | Default | Meaning |
|---|---|---|
| `task` | `hang_mugs` | Scene to load ([Tasks](tasks.md)) |
| `seed` | `0` | Initial condition in the task's bank; each new episode takes the next |
| `renderer` | `mujoco` | `mujoco` (OpenGL), `filament` or `blender` ([Rendering](rendering.md)) |
| `camera-size`, `fps` | `1280x720`, `30` | Camera render size and rate |
| `depth` | `false` | Also render and record depth |
| `viewer`, `viewer-port` | `true`, `8090` | 3D browser view |
| `assets` | pinned bundle | A local bundle directory instead |
| `config-dir` | `~/.config/raiden/sim` | Sim station configuration and database |
| `markers` | `false` | Print the base boards' ArUco grids, for `rd calibrate --sim` (on in a sim station) |
| `station` | `auto` | Attach to a running [sim station](station.md); `false` builds a separate world |
| `filament-device`, `blender-samples`, `blender-device`, `room` | | Renderer settings ([Rendering](rendering.md)) |
