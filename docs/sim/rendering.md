# Rendering
<!-- Copied from TRI-ML/raiden-sim@6196eee4a378 docs/guide/rendering.md by scripts/sync_sim_docs.py. Edit it in raiden-sim, not here. -->

All four station cameras are rendered at their calibrated poses with full
pinhole intrinsics. Three renderers, OpenGL, Filament and Blender, draw the same
scene, including flex skins and spill fields:

| Renderer | `--sim-renderer` | Speed | Use |
|---|---|---|---|
| MuJoCo (OpenGL) | `mujoco` (default) | Real time | Teleoperation, recording |
| Filament | `filament` | Real time on a GPU | Physically based images at interactive rates |
| Blender Cycles | `blender` | About 1 to 2 s per frame set | Photorealistic images: policies, re-rendering |

**MuJoCo (OpenGL).** Four 1280x720 cameras render in about 16 ms with shadows on a Linux
workstation GPU. On Apple silicon shadows cost about 45 ms, so `shadows=auto`
turns them off there to keep 30 fps.

**Filament.** MuJoCo 4.0's physically based renderer: image-based lighting, PBR
materials, soft shadows and tone mapping. Four 640x480 cameras take 10 to 17 ms
on an M1 Max and about 31 ms on an RTX A6000. It also runs on a CPU through
Mesa's lavapipe (`--sim-filament-device cpu`, Ubuntu's `mesa-vulkan-drivers`)
with identical pixels at about 1 s per frame set. Linux needs the Vulkan loader
(`libvulkan.so.1`).

**Blender.** Cycles renders the same cameras with the source textures and each
station's lights, film and Cycles settings from the asset bundle. A persistent
worker runs in Blender's own Python, installed by `raiden-sim blender-setup`.
Four 320x180 cameras at 16 samples take 1.1 to 1.3 s per frame set on an RTX
A6000 and 1.7 s on an M1 Max, so Blender renders in lockstep with the physics in
[`raiden-sim policy`](policies.md) and re-renders recordings, rather than serving
live commands.

## Re-rendering

Physics and appearance are decoupled: saved states can be rendered again with
another renderer or setting.

```bash
# A recorded episode, in place (the originals are kept as color.mujoco.mp4)
raiden-sim rerender data/raw/HangMugs/0000
```

Re-rendering draws no spills, because `.simcam` recordings do not carry the
spill field's state.

## Splat rooms

A room puts the simulated station inside a Gaussian splat of the real lab.
Blender renders the station with a
transparent background, depth and a floor that only catches its shadows; gsplat
renders the room from the same cameras; the two are combined by depth. Without
a room nothing changes.

The bundle holds one room per station (`rooms/russet3`, `rooms/taro`,
`rooms/yukon`). Rooms need Linux, an NVIDIA GPU and the `splat` extra:

```bash
uv pip install --python .venv/bin/python -e ".[viewer,splat]"
# PyPI's PyTorch is built for CUDA 13; with a CUDA 12 toolkit, use PyTorch's
uv pip install --python .venv/bin/python --reinstall-package torch torch \
  --index-url https://download.pytorch.org/whl/cu126

rd serve --sim --sim-task place_teabag_in_teapot --sim-renderer blender \
  --sim-room <bundle>/rooms/taro
raiden-sim rerender data/raw/PlaceTeaBagInTeapot/0000 --room <bundle>/rooms/taro
```

gsplat compiles its CUDA kernels when a room is first loaded (about two
minutes) with the CUDA toolkit at `CUDA_HOME` or the `nvcc` on the path, so
PyTorch must be built for that toolkit's CUDA major version. A room folder holds
`room.ply` (the splat) and `room.json` (the station's placement in the room and
the floor height). A room keeps its captured lighting, so the station's lighting
and shadows only approximate it, and views far from where the room was captured
show holes.

Without a room, the space around the station renders black in MuJoCo (OpenGL)
and as a flat world colour in Blender.
