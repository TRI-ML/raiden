# Depth backends

Raiden records stereo pairs. Live, `rd serve` computes depth with the backend
`--stereo-method` picks. Offline, the datasets [`rd convert`](conversion.md) writes carry the
rectified pairs of the ZED cameras instead of depth: compute it from them with the same backends
([Depth from the stereo pairs](dataset_format.md#depth-from-the-stereo-pairs)).

<video controls loop autoplay muted playsinline poster="../../assets/depth_backends_poster.webp" style="width:100%">
  <source src="../../assets/depth_backends.mp4" type="video/mp4">
</video>

*The ego camera during a Toast Bread demonstration, the same frames through the ZED SDK, Fast Foundation Stereo and
TRI Stereo (c64), with each backend's frame rate and GPU load measured offline on an NVIDIA RTX A6000 at 1280 × 720
(TRI Stereo through TensorRT in FP16, Fast Foundation Stereo in PyTorch FP32). The learned backends fill the holes
the SDK leaves on the arm and the objects; TRI Stereo does so at the SDK's speed.*

| Backend | Cameras | `--stereo-method` | Needs |
|---|---|---|---|
| On-device stereo | Intel RealSense D400 | always, for RealSense | Nothing: the camera computes depth itself (most D400 models add an IR projector; the D405 is passive stereo) |
| ZED SDK | ZED | `zed` (default) | ZED SDK, CUDA GPU. NEURAL_LIGHT mode |
| [TRI Stereo](#tri-stereo) | ZED | `tri_stereo`, `tri_stereo_filtered` | `tri-stereo` extra, the Git LFS weights, CUDA GPU |
| [Fast Foundation Stereo](#fast-foundation-stereo) | ZED | `ffs` | `ffs` extra, the pretrained checkpoint, CUDA GPU |

The learned backends give better depth at object boundaries and on thin
structures than the ZED SDK, and are GPU-heavy. For real-time use, compile
[TensorRT engines](#tensorrt); `rd serve` and `raiden.depth.backends.make_predictor` pick them
up automatically when present.

## TRI Stereo

TRI's learned stereo depth model, tailored for robot manipulation scenes, in
two variants:

| Variant | Flag | |
|---|---|---|
| `c64` | `--tri-stereo-variant c64` | Higher quality (default) |
| `c32` | `--tri-stereo-variant c32` | Faster, lighter |

For each variant Raiden uses the fastest backend it finds: a TensorRT
`.engine` file, else the `.onnx` model with ONNX Runtime. The models are
tracked in the repository with Git LFS under `weights/tri_stereo/`; Raiden
also looks in `~/.config/raiden/weights/tri_stereo/` first, so an installed
`rd` can use weights outside the checkout.

```bash
git lfs install && git lfs pull                              # once: fetch the ONNX models
uv tool install --reinstall -e ".[zed,tri-stereo]"            # onnxruntime-gpu

rd serve --stereo-method tri_stereo
rd serve --stereo-method tri_stereo --tri-stereo-variant c32
```

### Filtered depth

The network returns a dense `disparity` and a filtered `disp_sparse`, the same
map with the pixels it does not trust removed. `tri_stereo` converts the dense
map; `tri_stereo_filtered` converts `disp_sparse`, so depth is 0 (invalid)
wherever the network filtered a pixel out: typically occlusion edges,
textureless or specular surfaces, and regions only one camera sees. Both
variants and both backends support it.

```bash
rd serve --stereo-method tri_stereo_filtered --tri-stereo-variant c32
```

Depth is never interpolated: both maps are resized with nearest neighbour, so
the filtered map's holes stay holes and no depth is blended across an edge.

### Engines

```bash
rd make_tri_stereo_engine                    # c64 (default)
rd make_tri_stereo_engine --variant c32
```

The engine is written next to the ONNX model (`stereo_<variant>.engine`) and
used automatically from then on; the log shows `[TRIStereo-C64] Loaded TRT
engine`. See [TensorRT](#tensorrt) for the install.

```
weights/tri_stereo/
    stereo_c64.onnx  stereo_c64.onnx.data     # Git LFS
    stereo_c32.onnx  stereo_c32.onnx.data
    stereo_c64.engine  stereo_c32.engine      # rd make_tri_stereo_engine
```

## Fast Foundation Stereo

[Fast Foundation Stereo](https://github.com/NVlabs/Fast-FoundationStereo) is a
foundation model for stereo depth. Install it from the repository: the script
clones it into `third_party/` and, with `--download-weights`, puts the
pretrained checkpoint in `~/.config/raiden/weights/`.

```bash
uv run python scripts/install_ffs.py --download-weights
uv tool install --reinstall -e ".[zed,ffs]"

rd serve --stereo-method ffs
rd serve --stereo-method ffs --ffs-scale 0.5     # smaller input, faster (default 1.0)
rd serve --stereo-method ffs --ffs-iters 16      # more update iterations (default 8)
```

### Engines

Export the model to ONNX and compile both parts to TensorRT FP16 engines in
one step. The default input size (448×640) fits ZED HD720 images:

```bash
rd make_ffs_onnx --build-engines
```

| Flag | Default | |
|---|---|---|
| `--model-dir` | newest `~/.config/raiden/weights/*.pth` | Checkpoint to export |
| `--save-path` | `~/.config/raiden/weights/onnx/` | Output directory |
| `--height`, `--width` | `448`, `640` | ONNX input size (multiples of 32) |
| `--valid-iters` | `8` | Update iterations |
| `--max-disp` | `192` | Maximum disparity |
| `--build-engines` | off | Also compile the TensorRT engines |

With the engines in place, `--stereo-method ffs` uses them (`[FFS-TRT] Loaded
engines from …` in the log) and falls back to PyTorch when they are missing.

## TensorRT

Add NVIDIA's TensorRT apt repository following the
[local repo installation guide](https://docs.nvidia.com/deeplearning/tensorrt/latest/installing-tensorrt/installing.html#installation-steps-local-repo-method),
install the C++ tools, then the Python bindings through the extra that matches
your CUDA version:

```bash
sudo apt-get install --no-install-recommends libnvinfer-bin libnvinfer-dev libnvinfer-headers-dev
uv tool install --reinstall -e ".[zed,tri-stereo,tri-stereo-trt-cu12]"    # TRI Stereo, CUDA 12
uv tool install --reinstall -e ".[zed,ffs,ffs-trt-cu12]"                  # FFS, CUDA 12
```

Use the `-cu13` extras on CUDA 13. `sudo apt-get install tensorrt` fails on
Python 3.11 systems; see the
[FAQ](faq.md#sudo-apt-get-install-tensorrt-fails-with-python-version-conflict).
Check both halves:

```bash
trtexec --help
uv run python -c "import tensorrt; print(tensorrt.__version__)"
```

!!! note "Engines are machine-specific"
    TensorRT engines are compiled for the GPU and driver of the build machine.
    Recompile after upgrading drivers, CUDA or TensorRT, or on another GPU.

## Citations

```bibtex
@article{shankar2022learned,
  title={A learned stereo depth system for robotic manipulation in homes},
  author={Shankar, Krishna and Tjersland, Mark and Ma, Jeremy and Stone, Kevin and Bajracharya, Max},
  journal={IEEE Robotics and Automation Letters},
  volume={7}, number={2}, pages={2305--2312}, year={2022}
}

@article{wen2026fastfoundationstereo,
  title={{Fast-FoundationStereo}: Real-Time Zero-Shot Stereo Matching},
  author={Bowen Wen and Shaurya Dewan and Stan Birchfield},
  journal={CVPR}, year={2026}
}
```

TRI Stereo Depth is developed at Toyota Research Institute
([project page](https://sites.google.com/view/stereoformobilemanipulation)).
