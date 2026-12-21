# Replay

The `rd replay` command replays recorded follower arm motion on the physical
hardware. Two data sources are supported:

| Source | Flag | Description |
|---|---|---|
| Raw (default) | `--source raw` | Streams the joint commands of a recording's `robot_data.npz`. No IK. Use this to verify a recording before converting it. |
| LeRobot | `--source lerobot` | An episode of a dataset written by [`rd convert`](conversion.md): its commanded end-effector poses (`action.ee_pose`) through IK at each frame, the grippers from `action`. This checks the poses the dataset ships. |

!!! note
    Replay drives the **follower arms only**. Leader arms and cameras are not
    involved.

## Usage

Running `rd replay` with no arguments opens an interactive fzf selector over
`data/raw/`:

```bash
rd replay
```

Or point directly at a recording directory:

```bash
rd replay --recording-dir data/raw/pick_purrito/0000
```

For LeRobot replay, install the [`dataset` extra](installation/index.md#install-rd).
Keep `meta/raiden/episodes.jsonl` with the dataset so replay can recover each arm’s coordinate frame.
Replay solves IK for every selected keyframe before streaming.
A pose an arm can’t reach (usually a commanded joint past the IK model’s limits) replays at the closest pose IK found.
Raiden then reports, per arm, how many keyframes it missed, the median miss and the worst one, in millimetres and degrees.
Replay stops only if IK returns non-finite joints.

Omit `--episode` to select an episode with fzf.

```bash
rd replay --source lerobot --repo my-dataset --episode 12
```

## Options

| Flag | Default | Description |
|---|---|---|
| `--recording-dir` | interactive | A recording directory (`--source raw`) |
| `--source` | `raw` | Data source: `raw` or `lerobot` |
| `--repo` | | With `--source lerobot`: the dataset directory |
| `--episode` | fzf | With `--source lerobot`: `episode_id` or `episode_index` |
| `--arms` | `bimanual` | Which arms to replay: `bimanual` or `single` (left only) |
| `--speed` | `1.0` | Playback speed multiplier (e.g. `0.5` = half speed, `2.0` = double speed) |
| `--stride` | `1` | Use every N-th sample or frame |

## Workflow

1. The recording or episode is loaded. For `--source lerobot` the right arm's poses are brought
   from the world frame (the left arm's base) back into the right arm's base with the episode's
   `T_left_from_right`, and IK is solved for every frame.
2. Both follower arms move smoothly to the **first recorded pose** (3-second ramp).
3. Poses are streamed at `control_hz` (150 Hz), scaled by `--speed`.
4. On completion (or Ctrl-C), the arms return to their home positions.

## Example

```bash
# Replay raw recording at half speed for inspection
rd replay --speed 0.5

# Replay an episode of a converted dataset through IK, at half speed
rd replay --source lerobot --repo my-dataset --episode 0 --speed 0.5

# Replay a specific raw episode, single arm
rd replay --recording-dir data/raw/pick_purrito/0000 \
                 --arms single
```
