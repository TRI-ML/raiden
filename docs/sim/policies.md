# Running the released models
<!-- Copied from TRI-ML/raiden-sim@6196eee4a378 docs/guide/policies.md by scripts/sync_sim_docs.py. Edit it in raiden-sim, not here. -->

The Raiden models in the [Raiden collection](https://huggingface.co/collections/TRI-ML/raiden-6ae5333d542d17852c529acc)
(`*-raiden-multitask`: pi05, Foundry, Flex-pi, Cosmos3) are served with their own code on a GPU host, as each model
card says. `raiden-sim policy` is the station side: it sends a model what the stations sent and plays the returned
plans with the stations' executor.

```bash
# a task's initial conditions on a station of their own, as the models were evaluated
raiden-sim policy --model pi05 --server gpu-host:8000 --task ToastBread --ic 0-4
raiden-sim policy --model flexpi --server gpu-host:8000 --task SweepBeans --ic 0-9 --ood

# the running `raiden-sim station` (the panel's Policy command)
raiden-sim policy --model pi05 --server localhost:8000
```

| Option | |
|---|---|
| `--model` | `pi05`, `foundry`, `flexpi` or `cosmos3` |
| `--server` | the model server's `host:port` |
| `--task` | a station task (`HangMugs`, `PlaceTeaBagInTeapot`, `SweepBeans`, `MakeCoffee`, `ToastBread`, `CleanUpSpill`, `BuildSprinkler`, `SortUtensils`, `BikeRotorToolUse`); without it the model drives the running station |
| `--ic`, `--ood` | initial conditions of the task's ID bank (or OOD bank), e.g. `0-4` or `3,7` |
| `--renderer` | `blender` (default: the evaluations' observations), `filament` or `mujoco` (faster, without the look and the room) |
| `--out` | where each episode's videos and trace go (`policy_runs`) |
| `--seconds` | episode length instead of the task's (67.5 s tea bag, 90 s toast, 240 s spill, 300 s sprinkler, 135 s the others) |
| `--config-dir` | without `--task`: the running station's `--config-dir`, when it is not `~/.config/raiden/sim` |

## The executor

Each plan is a chunk of absolute joint targets at 30 Hz, row 0 at the tick its frames were captured. Before the first
plan nothing is commanded; the first 15 ticks blend from the measured pose. Then, on the arm joints: a leash to the
measured joints, a low-pass, an e-stop when a target jumps more than the model's limit in one tick, and a slew cap on
what is sent. Per model, as the stations ran them:

| Model | Plans | Leash | Low-pass | E-stop | Slew cap |
|---|---|---|---|---|---|
| pi05 | every 3 ticks, arriving 3 later; mean of the newest 6 covering a tick, weighted `exp(0.1 j)` | | | 0.2 rad | |
| Foundry | every 4 ticks, arriving 4 later; the same ensemble | | 0.15 | 0.2 rad | |
| Cosmos3 | every 14 ticks, arriving 13 later; the same ensemble | 0.2 rad | 0.4 | 0.5 rad | 0.1 rad |
| Flex-pi | 32 rows of each plan, then the arms hold 0.35 s while the next is made | | | 0.3 rad | 0.2 rad |

## Observations

- pi05: the head and wrist frames squeezed to 448 x 256 (the server pads them to 224), the 14 measured joints and the
  task prompt.
- Foundry: each camera's frames of the request tick and the tick before, shrunk to the server's geometry, and the two
  states.
- Cosmos3: the frames fitted inside 180 x 320, the right wrist as captured (the server turns it).
- Flex-pi: the frames stretched to the server's sizes and the 32-D end-effector state. When the server wants depth, each
  camera's right stereo view is rendered too and its depth computed by Raiden's TRI Stereo (`raiden.depth`, the c64
  ONNX model), as the stations computed it. Neither comes with the install: add the runtime with
  `uv pip install --python .venv/bin/python onnxruntime-gpu kornia`, and copy `stereo_c64.onnx` and
  `stereo_c64.onnx.data` from Raiden's `weights/tri_stereo/` (Git LFS) to `~/.config/raiden/weights/tri_stereo/`, or
  point `RAIDEN_TRI_STEREO_DIR` at the folder that has them.
  Without them `raiden-sim policy` stops before the first episode and says what is missing. Serve Flex-pi with
  `--infer-present-pointmap false` for RGB only.

The right wrist camera is mounted upside down; the models get it turned 180 degrees. The prompts are the ones the
models were evaluated with.

## A station of its own

With `--task`, each episode builds the evaluation's station: the gripper's Fin Ray friction and contact settings, the
task's materials, and the IC's real station as calibrated when its demonstration was recorded (the right arm levelled
to the station's usual height and tilt, scene and wrist cameras at their calibrations). The arms start from a real
demonstration's first state at home. The measured joints carry 1 mrad of noise and the grippers are read as a station
reads Fin Ray fingers that hold something: the carriage minus the fingers' give under the squeeze.

With Blender (`raiden-sim blender-setup`; the rooms need gsplat and CUDA), the station is rendered in layers over its
lab's Gaussian-splat room, then through the cameras' look
fitted to the training videos: exposure and white balance, the response curve, auto exposure, sharpening and a slight
blur. Physics runs as fast as it can; with Blender an episode takes far longer than its length.

Each episode writes `<Task>_<id|ood>_<ic>.json` (the IC and its demonstration, the station, the executor's settings,
the commands and measured joints every 0.1 s, the ticks of the requests and the timing) and one mp4 per camera at
10 fps. Success is not scored.

The calibrations, start states, gripper reading and look come from the asset bundle (`calibrations/`, `policy/`).

## The running station

Without `--task`, the model drives the running `raiden-sim station` like any attached command, with its arms, its
cameras and its renderer, in real time: a dense model's plan counts from the tick it arrives on, a chunk model's arms
hold while it plans. A warm-up request comes first (the server compiles the model). An e-stop, `--seconds` or Stop
holds the arms for a second and sends them home. The grippers report their carriage.
