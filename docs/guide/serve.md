# Running the policy server

The `rd serve` command starts a live inference server that streams camera
observations and robot proprioception to a remote policy over WebSocket using
the [chiral](https://github.com/TRI-ML/chiral) protocol.

--8<-- "assets/fig/serve.svg"

*The station stays a station: the server does depth, proprioception, IK and the safety limit, the policy only sees observations and sends actions.*

## Usage

```bash
rd serve
```

The server binds on `0.0.0.0:8765` by default.  Connect a chiral policy client
to `ws://<host>:8765`.

## Action space

By default the server operates in **EE pose** mode.  The policy receives
observations and returns a 20-D flat action vector:

```
[l_xyz(3), r_xyz(3), l_rot6d(6), r_rot6d(6), l_grip(1), r_grip(1)]
```

Poses are in each arm's own base frame (left arm in left-base frame, right arm
in right-base frame).

The server solves IK on-the-fly to convert the policy's EE pose target into
joint commands, seeding each solve from the current measured joint positions for
a warm-started, smooth solution.

To operate in **joint** mode instead (14-D, left arm then right):

```bash
rd serve --action-type joint
```

| `--action-type` | Action dims | Layout |
|---|---|---|
| `ee_pose` (default) | 20 | `l_xyz(3) + r_xyz(3) + l_rot6d(6) + r_rot6d(6) + l_grip(1) + r_grip(1)` |
| `joint` | 14 | `l_joints(7) + r_joints(7)` |

## Action rate

Each action is interpolated from the previous target over one control period,
`1 / --control-hz` seconds (default 10 Hz). Send actions at that rate: faster
actions queue behind the interpolation and fall behind. A policy trained at
30 Hz runs with `--control-hz 30`. The rate is reported in the server metadata
as `control_hz`.

## Depth backends

`--stereo-method` picks the depth backend for ZED cameras:
`zed` (default), `tri_stereo`, `tri_stereo_filtered` or `ffs`; see
[Depth backends](depth.md). For the learned backends, depth for all cameras
runs in one dedicated thread and the model is loaded once at startup.

```bash
rd serve --stereo-method tri_stereo --tri-stereo-variant c32
```

## Safety

The server enforces a per-step joint delta limit.  If any joint command deviates
from the current measured position by more than `--max-joint-delta` radians, the
server prints an error and calls `os._exit(1)` before sending the command.

```bash
# Tighter limit (default is 0.8 rad)
rd serve --max-joint-delta 0.1
```

The foot pedal, if present, is the [soft e-stop](safety.md#soft-e-stop): the
arms hold for 5 s, return home and the server exits. **Ctrl-C** does the same.

## Options

| Option | Default | Description |
|---|---|---|
| `--host` | `0.0.0.0` | WebSocket bind address |
| `--port` | `8765` | WebSocket port |
| `--action-type` | `ee_pose` | Action space: `ee_pose` (20-D IK) or `joint` (14-D direct) |
| `--stereo-method` | `zed` | Depth backend: `zed`, `ffs`, `tri_stereo` or `tri_stereo_filtered` |
| `--ffs-scale` | `1.0` | FFS input resize scale |
| `--ffs-iters` | `8` | FFS update iterations |
| `--tri-stereo-variant` | `c64` | TRI Stereo variant: `c64` or `c32` |
| `--max-joint-delta` | `0.8` | Safety limit in radians per step |
| `--control-hz` | `10` | Action rate: each action is interpolated over one period, so clients should send actions at this rate |
| `--no-depth` | `false` | Disable ZED depth sensing (skips NEURAL_LIGHT inference for faster startup and lower GPU load) |
| `--resize-images` | `384x384` | Resize images to `HxW` before sending to the policy. Pass empty string to disable. |
| `--camera-config-file` | `~/.config/raiden/camera.json` | Path to camera config |
| `--calibration-file` | `~/.config/raiden/calibration_results.json` | Path to calibration file |

Run `rd serve --help` for the full list.
