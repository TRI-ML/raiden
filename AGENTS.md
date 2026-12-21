# Raiden: guide for coding agents

Raiden is a data-collection toolkit for YAM bimanual robot arms: calibration,
teleoperation, multi-camera recording, conversion to LeRobot datasets, and a
live policy server. It is research software that
drives **real robot arms**; read the safety section before running anything.

User docs: `docs/guide/` (published at https://tri-ml.github.io/raiden/).
Contributor workflow: `CONTRIBUTING.md`.

## Commands

```bash
uv sync                          # locked deps + dev tools (needs git-lfs; see docs/guide/installation/)
uv run pytest                    # ~250 tests; no hardware, no GPU
uv run ruff check . && uv run ruff format --check .   # what CI enforces (ruff 0.15.0)
uv run pyright                   # basic mode; CI reports it, it does not gate yet
uv run --extra docs mkdocs build --strict             # docs site
python scripts/sync_sim_docs.py --check               # CI: docs/sim/ is an unmodified copy
uv run rd --help                 # the CLI
```

Python is 3.11 exactly (`requires-python = ">=3.11,<3.12"`). Linux x86_64.

## Layout

| Path | What it is |
|---|---|
| `raiden/entry.py` | `rd` entry point: picks the hardware backend (`--sim`), then runs `raiden/cli.py` |
| `raiden/cli.py` | Every `rd` subcommand, as tyro dataclasses (`TeleopCommand`, `RecordCommand`, …) |
| `raiden/hardware/` | `HardwareBackend` interface; `StationBackend` = real arms (i2rt over CAN) and cameras. Other backends register under the `raiden.hardware` entry point |
| `raiden/robot/` | Arm controller, leader/follower teleop, J-PARSE IK, replay, foot pedal |
| `raiden/control/` | Input devices for `--control`: `yam` (leader arms), `spacemouse`, `gello/`, `vr/` (Meta Quest) |
| `raiden/cameras/` | ZED and RealSense drivers, recording formats (`.svo2`, `.bag`) |
| `raiden/calibration/` | ChArUco boards, hand-eye and scene extrinsics, base frame, joint offsets |
| `raiden/depth/` | Stereo depth backends: TRI Stereo (ONNX/TensorRT), Fast Foundation Stereo |
| `raiden/tactile/` | Tactile sensors (OpenTac) for recording and conversion |
| `raiden/recorder.py`, `raiden/dataset/` | `rd record` → raw recording; `rd convert` → LeRobot v3.0 / v2.1 dataset |
| `raiden/server.py` | `rd serve`: live observations to a remote policy over the chiral protocol |
| `raiden/db/`, `raiden/tui/` | Episode metadata database and the `rd console` terminal UI |
| `raiden/s3_sync.py` | Optional S3 upload and discovery (only when `RAIDEN_S3_BUCKET` is set) |
| `raiden/robot_models/` | Robot model files by logical name; never build paths into the source tree yourself |
| `rig_config/` | Default calibration poses and gripper choice; users override in `~/.config/raiden/rig_config/` |
| `weights/tri_stereo/` | TRI Stereo ONNX weights (Git LFS files) |
| `third_party/i2rt/` | Git submodule: the YAM arm driver. Do not edit; ruff excludes it |
| `tests/` | pytest suite, mirroring the package (`tests/calibration/`, `tests/robot/`, …) |
| `docs/` | mkdocs-material site; `docs/sim/` is copied from raiden-sim (see below) |
| `scripts/` | Install helpers (udev rules, pyzed, FFS) and one-off tools |

User state lives in `~/.config/raiden/` (override with `RAIDEN_CONFIG_DIR`):
`camera.json`, `calibration_results.json`, `db/`, `weights/`, `rig_config/`.

## Invariants: do not break these

- **Station code never constructs hardware.** It asks the active `HardwareBackend`
  for arms and cameras. That is what lets [raiden-sim](https://github.com/TRI-ML/raiden-sim)
  run every `rd` command unchanged with `--sim`. Keep new hardware access behind
  the backend interface.
- **Joint order.** i2rt/MuJoCo order is reversed relative to pyroki/URDF order;
  code converts at the boundary (`[::-1]`) with a comment. Follow the existing pattern.
- **Dataset format.** `rd convert` output (LeRobot, plus `meta/raiden/`) is read by training
  code outside this repo. Changing a key, a frame convention or a file layout is
  a breaking change; document it in `CHANGELOG.md`.
- **`docs/sim/` is generated.** Edit the source in raiden-sim's `docs/guide/` and
  re-run `scripts/sync_sim_docs.py`; `docs/sim/SOURCE` pins the commit and hashes.
- **Dependencies are locked.** Change `pyproject.toml` and run `uv lock`;
  commit both. Do not loosen the `scikit-build-core<0.10` build constraint (see the comment).
- **Tests use fakes, never devices.** Arms, cameras, controllers and adb are faked
  in tests (see `tests/test_vr.py`, `tests/test_quest.py`). New tests must run on
  a machine with no hardware and no GPU.

## Safety

These commands move physical arms and must not be run by an agent unless a person at the station says so,
in that session: `rd teleop`, `rd record`, `rd replay`, `rd serve`,
`rd calibrate`, `rd record_calibration_poses`, `scripts/return_home.py`,
`scripts/reset_all_can.sh`. To exercise them without hardware, use
`--sim` with raiden-sim installed.

## Style

- ruff format and ruff check (default rules), line length 88.
- Type hints on public functions; pyright basic mode should stay clean for new code.
- Docstrings say what a function is for and its units and frames (metres, radians,
  which base frame), as the existing code does.
- Keep PRs small and focused; add a test with each behaviour change.
