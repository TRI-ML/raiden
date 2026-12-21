"""Stereo depth backends behind ``rd convert --stereo-method`` and ``rd dataset add-depth``.

One place picks and loads a predictor (:func:`make_predictor`), turns a rectified stereo pair into
metric depth aligned to the left image (:func:`predict_depth_m`), reads the per-camera disparity
offsets from a calibration snapshot (:func:`disparity_offsets`) and describes what ran
(:func:`predictor_info`), so the converter and the dataset tools compute depth the same way.

Methods:

* ``zed``: the ZED SDK's own depth (``DEPTH_MODE.NEURAL_LIGHT`` on the SVO2 playback); no
  predictor here, the camera computes it.
* ``tri_stereo`` / ``tri_stereo_filtered``: TRI Stereo (c32 / c64), TensorRT when an engine is
  built, else ONNX Runtime; ``_filtered`` converts the network's ``disp_sparse`` output.
* ``ffs``: Fast Foundation Stereo, TensorRT, ONNX or PyTorch.
"""

from __future__ import annotations

import hashlib
import inspect
from pathlib import Path
from typing import Dict, Iterable, Optional

import numpy as np

STEREO_METHODS = ("zed", "ffs", "tri_stereo", "tri_stereo_filtered")
LEARNED_METHODS = ("ffs", "tri_stereo", "tri_stereo_filtered")


def make_predictor(
    method: str,
    ffs_scale: float = 1.0,
    ffs_iters: int = 8,
    tri_stereo_variant: str = "c64",
    backend: str = "auto",
):
    """The depth predictor for a learned ``method`` (None for ``zed``), loaded lazily.

    ``backend`` (TRI Stereo only): ``auto`` (TensorRT if an engine exists and loads, else ONNX
    Runtime, like ``rd convert``), ``tensorrt`` or ``onnx``.
    """
    if method not in STEREO_METHODS:
        raise ValueError(
            f"stereo method must be one of {STEREO_METHODS}, got {method!r}"
        )
    if method == "zed":
        return None
    if method == "ffs":
        from raiden.depth.ffs import (
            FFSDepthPredictor,
            FFSOnnxDepthPredictor,
            FFSTrtDepthPredictor,
        )

        if FFSTrtDepthPredictor.engines_available():
            return FFSTrtDepthPredictor()
        if FFSOnnxDepthPredictor.models_available():
            return FFSOnnxDepthPredictor()
        return FFSDepthPredictor(scale=ffs_scale, iters=ffs_iters)

    from raiden.depth.tri_stereo import (
        TRIStereoOnnxDepthPredictor,
        TRIStereoTrtDepthPredictor,
        is_filtered,
    )

    filtered = is_filtered(method)
    if backend not in ("auto", "tensorrt", "onnx"):
        raise ValueError("backend must be auto, tensorrt or onnx")
    if backend in ("auto", "tensorrt") and TRIStereoTrtDepthPredictor.engine_available(
        variant=tri_stereo_variant
    ):
        pred = TRIStereoTrtDepthPredictor(variant=tri_stereo_variant, filtered=filtered)
        try:
            pred._ensure_loaded()
            return pred
        except RuntimeError as e:
            if backend == "tensorrt":
                raise
            print(f"[TRIStereo] TRT engine unusable ({e}), falling back to ONNX")
    elif backend == "tensorrt":
        raise RuntimeError(
            f"no TRI Stereo TensorRT engine for {tri_stereo_variant} (rd make_tri_stereo_engine)"
        )
    if TRIStereoOnnxDepthPredictor.model_available(variant=tri_stereo_variant):
        return TRIStereoOnnxDepthPredictor(
            variant=tri_stereo_variant, filtered=filtered
        )
    from raiden.depth.tri_stereo import missing_weights_message

    raise RuntimeError(missing_weights_message(tri_stereo_variant))


def _accepts_offset(predictor) -> bool:
    try:
        return "disparity_offset_px" in inspect.signature(predictor.predict).parameters
    except (TypeError, ValueError):
        return False


def predict_depth_m(
    predictor,
    left_bgr: np.ndarray,
    right_bgr: np.ndarray,
    fx: float,
    baseline_m: float,
    disparity_offset_px: float = 0.0,
) -> np.ndarray:
    """Metric depth (float32 m, 0 = invalid) aligned to the rectified left image.

    ``fx`` and ``disparity_offset_px`` refer to the input images' resolution. The offset is added
    to the network's disparity; predictors without that argument (TensorRT, FFS) are corrected
    afterwards with :func:`raiden.depth.tri_stereo.correct_depth`, which is exact.
    """
    if not disparity_offset_px:
        return predictor.predict(left_bgr, right_bgr, fx, baseline_m)
    if _accepts_offset(predictor):
        return predictor.predict(
            left_bgr, right_bgr, fx, baseline_m, disparity_offset_px=disparity_offset_px
        )
    from raiden.depth.tri_stereo import correct_depth

    depth = predictor.predict(left_bgr, right_bgr, fx, baseline_m)
    return correct_depth(depth, fx, baseline_m, disparity_offset_px)


def disparity_offsets(calib: Optional[dict], names: Iterable[str]) -> Dict[str, float]:
    """``cameras.<name>.stereo.disparity_offset_px`` (at 1280 px) of a calibration snapshot."""
    out: Dict[str, float] = {}
    cams = (calib or {}).get("cameras") or {}
    for name in names:
        off = ((cams.get(name) or {}).get("stereo") or {}).get("disparity_offset_px")
        if off:
            out[name] = float(off)
    return out


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def predictor_info(predictor, method: str, variant: Optional[str] = None) -> dict:
    """What ran: model, variant, backend, weight files with sha256, input size, output."""
    if predictor is None:
        return {
            "name": "ZED SDK depth",
            "backend": "zed-sdk",
            "depth_mode": "NEURAL_LIGHT",
        }
    cls = type(predictor).__name__
    info: dict = {"class": cls}
    files = []
    if method.startswith("tri_stereo"):
        info["name"] = "TRI Stereo"
        info["variant"] = variant or getattr(predictor, "_variant", None)
        info["output"] = (
            "disp_sparse" if getattr(predictor, "_filtered", False) else "disparity"
        )
        if hasattr(predictor, "_onnx_path"):
            info["backend"] = "onnxruntime"
            p = Path(predictor._onnx_path)
            files = [p, p.with_name(p.name + ".data")]
            sess = getattr(predictor, "_session", None)
            if sess is not None:
                info["provider"] = sess.get_providers()[0]
            try:
                import onnxruntime as ort

                info["backend_version"] = ort.__version__
            except ImportError:
                pass
        elif hasattr(predictor, "_engine_path"):
            info["backend"] = "tensorrt"
            files = [Path(predictor._engine_path)]
            try:
                import tensorrt as trt

                info["backend_version"] = trt.__version__
            except ImportError:
                pass
        else:
            info["backend"] = cls
        if getattr(predictor, "_model_h", 0):
            info["input_size"] = [int(predictor._model_h), int(predictor._model_w)]
        info["resize"] = (
            "left/right resized to input_size (bilinear); disparity scaled by W/input_w; "
            "depth nearest-neighbour to the image size"
        )
    elif method == "ffs":
        info["name"] = "Fast Foundation Stereo"
        info["backend"] = {
            "FFSDepthPredictor": "torch",
            "FFSOnnxDepthPredictor": "onnxruntime",
            "FFSTrtDepthPredictor": "tensorrt",
        }.get(cls, cls)
        for attr in ("_scale", "_iters"):
            if hasattr(predictor, attr):
                info[attr.strip("_")] = getattr(predictor, attr)
        if cls == "FFSDepthPredictor":  # the newest *.pth, as _ensure_loaded picks it
            from raiden.depth import ffs as _ffs

            files = sorted(
                Path(_ffs._WEIGHTS_DIR).glob("*.pth"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )[:1]
        elif getattr(predictor, "_onnx_dir", None):
            files = sorted(
                p
                for p in Path(predictor._onnx_dir).glob("*")
                if p.suffix in (".onnx", ".data", ".engine", ".yaml")
            )
    info["weights"] = {
        p.name: {"bytes": p.stat().st_size, "sha256": _sha256(p)}
        for p in files
        if p.exists() and p.is_file()
    }
    return info


__all__ = [
    "LEARNED_METHODS",
    "STEREO_METHODS",
    "disparity_offsets",
    "make_predictor",
    "predict_depth_m",
    "predictor_info",
]
