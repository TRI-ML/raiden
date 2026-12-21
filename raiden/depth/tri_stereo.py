"""TRI Stereo depth estimation wrapper.

Wraps TRI's learned stereo depth model as an alternative stereo depth
backend for ZED cameras in ``rd convert``.

Two variants are supported: ``c32`` (lighter) and ``c64`` (higher quality).

The network returns a dense ``disparity`` and a filtered ``disp_sparse`` (the
dense map with its unreliable pixels removed), plus a low-resolution
confidence. ``stereo_method="tri_stereo"`` converts the dense map;
``"tri_stereo_filtered"`` converts ``disp_sparse`` instead (``filtered=True``
on either predictor), so the depth keeps only the pixels the network trusts
and is 0 elsewhere.
Two inference backends are supported in order of preference:

1. **TensorRT** — fastest; requires a pre-compiled ``.engine`` file.
2. **ONNX Runtime** — no compilation needed; requires a ``.onnx`` file.

Model files
-----------
Model files are searched in order:

1. ``$RAIDEN_TRI_STEREO_DIR`` — if set
2. ``~/.config/raiden/weights/tri_stereo/`` — user config (subdirectory)
3. ``~/.config/raiden/weights/`` — user config (flat layout)
4. ``<repo>/weights/tri_stereo/`` — tracked via git-lfs (canonical; only in a clone)

A Git LFS pointer (a clone without ``git lfs pull``) counts as missing.

=============  ===========================
Backend        Filename
=============  ===========================
ONNX c32       ``stereo_c32.onnx``
ONNX c64       ``stereo_c64.onnx``
TensorRT c32   ``stereo_c32.engine``
TensorRT c64   ``stereo_c64.engine``
=============  ===========================
"""

import os
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

# Search order for model files.
_SEARCH_DIRS = [
    *(
        [Path(os.environ["RAIDEN_TRI_STEREO_DIR"])]
        if os.environ.get("RAIDEN_TRI_STEREO_DIR")
        else []
    ),
    Path.home() / ".config" / "raiden" / "weights" / "tri_stereo",
    Path.home() / ".config" / "raiden" / "weights",
    Path(__file__).parent.parent.parent / "weights" / "tri_stereo",
]


def _is_lfs_pointer(p: Path) -> bool:
    """A Git LFS pointer file (a clone without ``git lfs pull``), not the model."""
    try:
        with open(p, "rb") as f:
            return f.read(40).startswith(b"version https://git-lfs")
    except OSError:
        return False


def missing_weights_message(variant: str) -> str:
    """What to do when no usable TRI Stereo model is found, for a clone or an install."""
    dirs = ", ".join(str(d) for d in _SEARCH_DIRS)
    return (
        f"No TRI Stereo model for variant '{variant}' (searched {dirs}). In a clone of "
        "Raiden: git lfs pull. Otherwise copy stereo_{v}.onnx and stereo_{v}.onnx.data from "
        "the repository's weights/tri_stereo/ (Git LFS) into ~/.config/raiden/weights/"
        "tri_stereo/ (or set RAIDEN_TRI_STEREO_DIR), and install the runtime: "
        'uv pip install "raiden[tri-stereo]".'
    ).replace("{v}", variant)


def _resolve_checkpoint(variant: str, ext: str) -> Path:
    """Return the path for a given variant and file extension.

    Searches ``weights/tri_stereo/`` in the repo first, then
    ``~/.config/raiden/weights/tri_stereo/``.  Returns the first path that
    exists, or the repo path (as a canonical default) if neither does.

    Parameters
    ----------
    variant : str
        ``"c32"`` or ``"c64"``.
    ext : str
        File extension without leading dot, e.g. ``"onnx"`` or ``"engine"``.
    """
    filename = f"stereo_{variant}.{ext}"
    for d in _SEARCH_DIRS:
        p = d / filename
        if p.exists() and not _is_lfs_pointer(p):
            return p
    return _SEARCH_DIRS[0] / filename


def _disp_to_depth(
    disp: np.ndarray,
    fx: float,
    baseline: float,
) -> np.ndarray:
    """Convert a disparity map (pixels) to a depth map (meters).

    Parameters
    ----------
    disp : np.ndarray
        Disparity in pixels at the *model input* resolution.
    fx : float
        Focal length in pixels at the *model input* resolution.
    baseline : float
        Stereo baseline in meters.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        depth = np.where(disp > 1e-3, fx * baseline / disp, 0.0).astype(np.float32)
    return depth


def is_filtered(stereo_method: str) -> bool:
    """True for ``tri_stereo_filtered``: depth from the network's ``disp_sparse`` output."""
    return stereo_method == "tri_stereo_filtered"


def _upsample(
    depth_model: np.ndarray, size: tuple, filtered: bool = False
) -> np.ndarray:
    """Resize a model-resolution depth map to the image's (W, H), with nearest neighbour.

    Depth is never interpolated: bilinear (or Lanczos) would blend depths
    across object edges, and the filtered map's holes (0 = invalid) with their
    neighbours, into values that exist nowhere. ``filtered`` is kept for the
    callers; both maps resize the same way.
    """
    if depth_model.shape[::-1] == tuple(size):
        return depth_model
    return cv2.resize(depth_model, size, interpolation=cv2.INTER_NEAREST)


def correct_depth(
    depth: np.ndarray,
    fx: float,
    baseline: float,
    disparity_offset_px: float,
) -> np.ndarray:
    """Remove a camera's constant stereo disparity offset from an existing depth map.

    The ZED rectified pairs on the YAM stations carry a constant disparity
    offset: against the base boards' PnP planes, TRI Stereo c64 (and
    FoundationStereo alike) read -1.2..-1.4 px on the ego cameras (6-7 mm short
    at 0.58 m), about -2 px on the scene cameras (21 mm at 0.83 m) and
    -2.3..-2.75 px on most wrist cameras (2026-11-08). Depth is fx*B/disparity,
    so the correction is exact: ``fx`` and ``disparity_offset_px`` must refer to
    the depth map's own resolution (offsets measured at 1280 px scale by
    width/1280). Also used to fix depth already stored in datasets.
    """
    fxB = float(fx) * float(baseline)
    with np.errstate(divide="ignore", invalid="ignore"):
        disp = np.where(depth > 0, fxB / depth, 0.0)
        out = np.where(
            disp > 0, fxB / np.maximum(disp + disparity_offset_px, 1e-6), 0.0
        )
    return out.astype(np.float32)


# ---------------------------------------------------------------------------
# ONNX Runtime backend
# ---------------------------------------------------------------------------


class TRIStereoOnnxDepthPredictor:
    """Depth predictor backed by the TRI Stereo model (ONNX Runtime).

    The ONNX model has a fixed input resolution baked in at export time.
    Input images are resized to that resolution before inference.

    Parameters
    ----------
    variant : str
        Model variant: ``"c32"`` or ``"c64"``.
    onnx_path : str or None
        Path to the ``.onnx`` file.  Defaults to
        ``~/.config/raiden/weights/tri_stereo/stereo_{variant}.onnx``.
    use_cuda : bool
        Use CUDA execution provider when available (default True).
    filtered : bool
        Convert the network's ``disp_sparse`` output instead of the dense
        ``disparity`` (``stereo_method="tri_stereo_filtered"``).
    """

    def __init__(
        self,
        variant: str = "c64",
        onnx_path: Optional[str] = None,
        use_cuda: bool = True,
        filtered: bool = False,
    ) -> None:
        self._variant = variant
        self._filtered = filtered
        self._onnx_path = (
            Path(onnx_path) if onnx_path else _resolve_checkpoint(variant, "onnx")
        )
        self._use_cuda = use_cuda
        self._session = None
        self._model_h: int = 0
        self._model_w: int = 0
        self._t_inference: float = 0.0
        self._n_calls: int = 0

    @staticmethod
    def model_available(variant: str = "c64", onnx_path: Optional[str] = None) -> bool:
        """Return True if the ONNX model file exists."""
        p = Path(onnx_path) if onnx_path else _resolve_checkpoint(variant, "onnx")
        return p.exists() and not _is_lfs_pointer(p)

    def _ensure_loaded(self) -> None:
        if self._session is not None:
            return

        # Import torch first so its bundled cuDNN is loaded into the process
        # before onnxruntime tries to find libcudnn.so.9 via dlopen.
        import torch  # noqa: PLC0415, F401

        try:
            import onnxruntime as ort  # noqa: PLC0415
        except ImportError as exc:
            raise RuntimeError(
                'onnxruntime is not installed. Run: uv pip install "raiden[tri-stereo]"'
            ) from exc

        if not self._onnx_path.exists() or _is_lfs_pointer(self._onnx_path):
            raise RuntimeError(missing_weights_message(self._variant))

        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if self._use_cuda
            else ["CPUExecutionProvider"]
        )
        session = ort.InferenceSession(str(self._onnx_path), providers=providers)

        # Read the fixed input shape from the model.
        shape = session.get_inputs()[0].shape  # [1, 3, H, W]
        self._model_h = int(shape[2])
        self._model_w = int(shape[3])
        self._session = session

        active_provider = session.get_providers()[0]
        print(
            f"[TRIStereo-{self._variant.upper()}] Loaded ONNX model: {self._onnx_path.name}"
            f" (input: {self._model_h}x{self._model_w}, provider: {active_provider},"
            f" output: {'disp_sparse' if self._filtered else 'disparity'})"
        )

    def predict(
        self,
        left_bgr: np.ndarray,
        right_bgr: np.ndarray,
        fx: float,
        baseline: float,
        disparity_offset_px: float = 0.0,
    ) -> np.ndarray:
        """Run TRI Stereo ONNX inference and return a depth map in meters.

        ``disparity_offset_px`` (at the original resolution) is the camera's
        measured stereo disparity offset (see ``correct_depth``), added to the
        network's disparity before conversion; 0 keeps the old behaviour.

        Parameters
        ----------
        left_bgr, right_bgr : np.ndarray
            BGR uint8 images (H, W, 3).
        fx : float
            Left-camera focal length in pixels at the *original* resolution.
        baseline : float
            Stereo baseline in meters.

        Returns
        -------
        np.ndarray
            float32 (H, W) depth map in meters.  0 = invalid.
        """
        self._ensure_loaded()

        H, W = left_bgr.shape[:2]
        mH, mW = self._model_h, self._model_w

        def prepare(bgr: np.ndarray) -> np.ndarray:
            resized = cv2.resize(bgr, (mW, mH), interpolation=cv2.INTER_LINEAR)
            return (resized.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]

        left_np = prepare(left_bgr)
        right_np = prepare(right_bgr)

        t0 = time.perf_counter()
        disparity, disp_sparse, _confidence = self._session.run(
            None, {"left_image": left_np, "right_image": right_np}
        )
        t1 = time.perf_counter()

        # disparity / disp_sparse shape: (1, 1, mH, mW); disp_sparse is 0 where filtered out
        disp_np = (
            (disp_sparse if self._filtered else disparity).reshape(mH, mW).clip(0, None)
        )
        if disparity_offset_px:
            disp_np = np.where(
                disp_np > 1e-3, disp_np + disparity_offset_px * (mW / W), 0.0
            )

        # Focal length at model resolution.
        fx_scaled = fx * (mW / W)
        depth_model = _disp_to_depth(disp_np, fx_scaled, baseline)

        # Upsample to original resolution.
        depth = _upsample(depth_model, (W, H), self._filtered)

        self._t_inference += t1 - t0
        self._n_calls += 1
        return depth

    def timing_summary(self) -> str:
        if self._n_calls == 0:
            return "no calls yet"
        avg_ms = self._t_inference / self._n_calls * 1000
        return f"inference={avg_ms:.0f}ms  (avg over {self._n_calls} calls)"


# ---------------------------------------------------------------------------
# TensorRT backend
# ---------------------------------------------------------------------------


class TRIStereoTrtDepthPredictor:
    """Depth predictor backed by the TRI Stereo model (TensorRT).

    Requires a pre-compiled TensorRT ``.engine`` file.  The engine is compiled
    for a fixed input resolution.

    Parameters
    ----------
    variant : str
        Model variant: ``"c32"`` or ``"c64"``.
    engine_path : str or None
        Path to the ``.engine`` file.  Defaults to
        ``~/.config/raiden/weights/tri_stereo/stereo_{variant}.engine``.
    filtered : bool
        Convert the engine's ``disp_sparse`` output instead of the dense
        ``disparity`` (``stereo_method="tri_stereo_filtered"``).
    """

    def __init__(
        self,
        variant: str = "c64",
        engine_path: Optional[str] = None,
        filtered: bool = False,
    ) -> None:
        self._variant = variant
        self._filtered = filtered
        self._engine_path = (
            Path(engine_path) if engine_path else _resolve_checkpoint(variant, "engine")
        )
        self._context = None
        self._model_h: int = 0
        self._model_w: int = 0
        self._t_inference: float = 0.0
        self._n_calls: int = 0

    @staticmethod
    def engine_available(
        variant: str = "c64", engine_path: Optional[str] = None
    ) -> bool:
        """Return True if the TensorRT engine file exists."""
        p = Path(engine_path) if engine_path else _resolve_checkpoint(variant, "engine")
        return p.exists()

    def _ensure_loaded(self) -> None:
        if self._context is not None:
            return

        try:
            import tensorrt as trt  # noqa: PLC0415
            import torch  # noqa: PLC0415, F401
        except ImportError as exc:
            raise RuntimeError(
                "tensorrt or torch is not installed. "
                "See docs/guide/tensorrt.md for setup instructions."
            ) from exc

        if not self._engine_path.exists():
            raise RuntimeError(
                f"TRI Stereo TensorRT engine not found: {self._engine_path}. "
                "Run: rd make_tri_stereo_engine"
            )

        trt_logger = trt.Logger(trt.Logger.ERROR)
        trt_runtime = trt.Runtime(trt_logger)
        with open(self._engine_path, "rb") as f:
            engine = trt_runtime.deserialize_cuda_engine(f.read())

        if engine is None:
            raise RuntimeError(
                f"Failed to deserialize TRI Stereo TRT engine: {self._engine_path}. "
                "The engine was likely compiled with a different TensorRT version. "
                "Recompile it with: rd make_tri_stereo_engine"
            )

        # Infer input H×W from tensor dimensions.
        context = engine.create_execution_context()
        # Tensor 0 is the left image: (1, 3, H, W)
        input_name = engine.get_tensor_name(0)
        binding_shape = engine.get_tensor_shape(input_name)
        self._model_h = int(binding_shape[2])
        self._model_w = int(binding_shape[3])
        self._engine = engine
        self._context = context

        print(
            f"[TRIStereo-{self._variant.upper()}] Loaded TRT engine: {self._engine_path.name}"
            f" (input: {self._model_h}x{self._model_w},"
            f" output: {'disp_sparse' if self._filtered else 'disparity'})"
        )

    def predict(
        self,
        left_bgr: np.ndarray,
        right_bgr: np.ndarray,
        fx: float,
        baseline: float,
    ) -> np.ndarray:
        """Run TRI Stereo TensorRT inference and return a depth map in meters.

        Parameters
        ----------
        left_bgr, right_bgr : np.ndarray
            BGR uint8 images (H, W, 3).
        fx : float
            Left-camera focal length in pixels at the *original* resolution.
        baseline : float
            Stereo baseline in meters.

        Returns
        -------
        np.ndarray
            float32 (H, W) depth map in meters.  0 = invalid.
        """
        import torch

        self._ensure_loaded()

        H, W = left_bgr.shape[:2]
        mH, mW = self._model_h, self._model_w

        def prepare(bgr: np.ndarray) -> "torch.Tensor":
            resized = cv2.resize(bgr, (mW, mH), interpolation=cv2.INTER_LINEAR)
            t = torch.from_numpy(resized.astype(np.float32) / 255.0)
            return t.permute(2, 0, 1).unsqueeze(0).cuda().contiguous()

        left_t = prepare(left_bgr)
        right_t = prepare(right_bgr)

        disparity = torch.zeros((1, 1, mH, mW), dtype=torch.float32, device="cuda")
        disparity_sparse = torch.zeros(
            (1, 1, mH, mW), dtype=torch.float32, device="cuda"
        )
        confidence = torch.zeros(
            (1, 1, mH // 4, mW // 4), dtype=torch.float32, device="cuda"
        )

        trt_buffers = [
            left_t.data_ptr(),
            right_t.data_ptr(),
            disparity.data_ptr(),
            disparity_sparse.data_ptr(),
            confidence.data_ptr(),
        ]

        t0 = time.perf_counter()
        self._context.execute_v2(trt_buffers)
        torch.cuda.synchronize()
        t1 = time.perf_counter()

        out = disparity_sparse if self._filtered else disparity
        disp_np = out.cpu().numpy().reshape(mH, mW).clip(0, None)
        del left_t, right_t, disparity, disparity_sparse, confidence, out

        fx_scaled = fx * (mW / W)
        depth_model = _disp_to_depth(disp_np, fx_scaled, baseline)

        depth = _upsample(depth_model, (W, H), self._filtered)

        self._t_inference += t1 - t0
        self._n_calls += 1
        return depth

    def timing_summary(self) -> str:
        if self._n_calls == 0:
            return "no calls yet"
        avg_ms = self._t_inference / self._n_calls * 1000
        return f"inference={avg_ms:.0f}ms  (avg over {self._n_calls} calls)"
