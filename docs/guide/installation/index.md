# Installation

## Requirements

- Linux x86_64 (Ubuntu 22.04 or 24.04) and [uv](https://docs.astral.sh/uv/)
  (`curl -LsSf https://astral.sh/uv/install.sh | sh`); uv installs Python 3.11
- [Git LFS](https://git-lfs.com) (`sudo apt install git-lfs && git lfs install`):
  the TRI Stereo weights and the Quest headset app are LFS files. If you cloned
  before installing it, run `git lfs install && git lfs pull` in the repository
- libEGL for MuJoCo's headless OpenGL (`sudo apt install libegl1`; desktop
  Ubuntu has it)
- About 10 GB of disk for the environment. No GPU or robot is needed to
  install, run the tests or try Raiden in [simulation](../../sim/index.md)
- For ZED cameras: an NVIDIA GPU with CUDA and the
  [ZED SDK](https://www.stereolabs.com/developers/). RealSense cameras need
  neither.

## Install `rd`

Clone with submodules, add the hardware SDKs, then install `rd` as a shell
command with the extras for your hardware:

```bash
git clone --recurse-submodules https://github.com/TRI-ML/raiden.git
cd raiden
uv run python scripts/install_pyzed.py        # ZED only: the pyzed wheel matching your ZED SDK

uv tool install -e ".[zed]"                   # ZED cameras
uv tool install -e ".[realsense]"             # RealSense cameras
uv tool install -e ".[zed,dataset]"           # ZED recording and LeRobot conversion
uv tool install -e ".[zed,quest]"             # + Meta Quest VR controllers
uv tool install -e ".[zed,tri-stereo]"        # + TRI Stereo depth
uv tool install -e ".[zed,ffs]"               # + Fast Foundation Stereo depth
rd --help
```

| Extra | Adds |
|---|---|
| `zed` | ZED SDK Python bindings (`pyzed`, downloaded by the script) |
| `realsense` | `pyrealsense2` |
| `dataset` | PyAV and PyArrow for `rd convert`, `rd visualize` and `rd replay --source lerobot` |
| `quest` | `oculus_reader` for [VR](../controllers/vr.md) with a Meta Quest (Git LFS) |
| `tri-stereo`, `tri-stereo-trt-cu12/13` | [TRI Stereo](../depth.md#tri-stereo) with ONNX Runtime, plus TensorRT |
| `ffs`, `ffs-trt-cu12/13` | [Fast Foundation Stereo](../depth.md#fast-foundation-stereo), plus TensorRT |

Extras combine, e.g. `".[zed,quest,tri-stereo]"`. Re-run
`uv tool install --reinstall -e ".[<extras>]"` whenever you change extras or
pull updates. If you cloned without `--recurse-submodules`, run
`git submodule update --init` first.

## Arms

Raiden runs **bimanual** by default; `--arms single` on any command uses the
left arm alone. In single-arm mode the one arm is always the **left** arm and
the global frame is its base, so recordings from both setups share one
convention ([Data layout](../data.md#conventions)). The CAN interfaces are named
in [Assembly](../assembly.md#arms); after a reboot bring them up with
`rd reset_can`.

## Development install

To work on Raiden itself, use a project environment instead of `uv tool install`.
`uv sync` installs the locked dependencies plus the development tools (pytest,
ruff, pyright):

```bash
uv sync                      # add --extra zed etc. for hardware extras
uv run pytest                # no hardware or GPU needed
uv run ruff check . && uv run ruff format --check .
```

See [CONTRIBUTING.md](https://github.com/TRI-ML/raiden/blob/main/CONTRIBUTING.md)
for the workflow.

## Next

A real station: the [hardware](../hardware.md), its [assembly](../assembly.md) and the
[calibration](../calibration.md). The simulation: [Simulation › Install](../../sim/index.md#install). Then pick a
[controller](../controllers/index.md) and [record](../recording.md).
