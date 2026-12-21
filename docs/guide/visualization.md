# Visualization

<video controls loop autoplay muted style="width:100%">
  <source src="https://s3.us-east-1.amazonaws.com/tri-ml-public.s3.amazonaws.com/github/raiden/visualization.mp4" type="video/mp4">
</video>

`rd visualize` opens an episode of a dataset written by [`rd convert`](conversion.md) (a LeRobot
repo, v3.0 or v2.1) in the [Rerun](https://rerun.io) viewer: every camera's video in its frustum
at its pose of each frame, the end-effector trajectories, the joints and commands, and the robot
model moving with the recorded joints.

## Usage

```bash
rd visualize --path my-dataset                        # pick the episode (fzf)
rd visualize --path my-dataset --episode 12           # by episode_index
rd visualize --path my-dataset --episode ToastBread__taro_2026-09-08T11-16-52.805070
rd visualize --path my-dataset --episode 12 --save ep12.rrd   # a recording file (rerun ep12.rrd)
```

The videos are logged as Rerun video assets: nothing is decoded in Python and the viewer seeks
the files itself, so even long episodes open quickly.

## Browser viewer (SSH tunnel)

Pass `--web` to serve the viewer over HTTP instead of spawning the native
desktop app.  This is useful when working over an SSH connection:

```bash
rd visualize --path my-dataset --web
```

The command prints a URL and the SSH tunnel command to use:

```
Open in browser: http://localhost:9090?url=rerun%2Bhttp%3A%2F%2Flocalhost%3A9091%2Fproxy
SSH tunnel:      ssh -L 9090:localhost:9090 -L 9091:localhost:9091 <host>
```

On your local machine, run the printed `ssh` command (or add the `-L` flags to
your existing SSH session), then open the URL in a browser.  The process keeps
running until you press **Ctrl-C**. The default web port is `9090`; change it with
`--web-port`.

## Options

| Option | Default | Description |
|---|---|---|
| `--path` | *required* | The dataset directory (`rd convert --out`) |
| `--episode` | fzf | `episode_id` or `episode_index` |
| `--save` | | Write a Rerun recording (`.rrd`) instead of opening a viewer |
| `--right-eye` | off | Also show the ZED cameras' right eyes |
| `--no-robot-model` | | Skip the 3D robot model |
| `--stride` | `1` | Log every N-th frame |
| `--web` | `false` | Serve viewer over HTTP for browser access |
| `--web-port` | `9090` | HTTP port for the web viewer |

## What is logged

| Rerun path | Content |
|---|---|
| `world/cameras/<cam>` | Camera pose per frame (`Transform3D`) + intrinsics (`Pinhole`) |
| `world/cameras/<cam>/video` | The camera's video (`observation.images.<cam>`), frame by frame |
| `world/cameras/<cam>/right_eye` | With `--right-eye`: the right eye of a ZED camera |
| `world/ee/left`, `world/ee/right` | End-effector pose per frame (`observation.ee_pose`) |
| `trajectory/left`, `trajectory/right` | The whole EE trajectory as a static 3-D line (blue, red) |
| `world/left`, `world/right` | The robot meshes at the measured joints |
| `joints/<side>/<joint>`, `commands/<side>/<joint>` | `observation.state` and `action` |
| `dagger/control_source` | recordings with operator takeover (HG-DAgger): 0 = policy, 1 = human |
| `info` | Episode id, task, instruction, status |

Use the Rerun timeline to scrub through frames. The `frame` timeline is the episode's
`frame_index`.
