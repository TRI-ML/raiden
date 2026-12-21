"""Stereo pairs and depth of a converted dataset: plain numpy helpers (no GPU, no ZED SDK).

A ZED camera's ``observation.images.<cam>`` and ``observation.images.<cam>_right_eye`` are the
rectified left and right eye of one decode, upright (``rotated_180`` cameras rotated by 180
degrees). :func:`pair_for_matching` turns them back into the pair the stereo models take,
:func:`upright` brings the depth computed on it back to the rgb's orientation, and
:func:`to_mm` / :func:`to_m` convert units. :func:`image_shift` and :func:`vertical_disparity`
are the write-time checks of the pairs (``rd convert``).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

#: output resolution -> subsampling factor of the rgb pixel grid
RESOLUTIONS: Dict[str, int] = {"full": 1, "half": 2}
#: depth written outside this range (mm, inclusive) becomes 0 = invalid
DEFAULT_VALID_RANGE_MM: Tuple[int, int] = (1, 20000)
UINT16_MAX = 65535
CLIP_POLICY = (
    "metres x 1000 rounded to the nearest mm; values outside valid_range_mm, NaN and inf are "
    "written as 0 (invalid). Nothing is saturated: uint16 mm could hold up to 65.535 m, but "
    "valid_range_mm[1] <= 65535 means a far reading is dropped, never clamped to a fake distance."
)


def pair_for_matching(
    left_rgb: np.ndarray, right_rgb: np.ndarray, rotated_180: bool
) -> Tuple[np.ndarray, np.ndarray]:
    """``observation.images.<cam>`` + ``..._right_eye`` frames (upright RGB) -> the rectified
    (left, right) pair in BGR and in the sensor's orientation, what the stereo models take.

    ``rotated_180`` cameras are stored upright, i.e. rotated by 180 degrees; rotated back, the left
    eye is on the left again and the disparity positive. Depth computed on this pair is brought
    upright again with :func:`upright`.
    """
    left, right = left_rgb[:, :, ::-1], right_rgb[:, :, ::-1]
    if rotated_180:
        left, right = left[::-1, ::-1], right[::-1, ::-1]
    return np.ascontiguousarray(left), np.ascontiguousarray(right)


def upright(img: np.ndarray, rotated_180: bool) -> np.ndarray:
    """Rotate an image of the sensor's orientation like the rgb (180 degrees for ``rotated_180``)."""
    return np.ascontiguousarray(img[::-1, ::-1]) if rotated_180 else img


def _upsampled_dft(R: np.ndarray, region: int, factor: int, offsets) -> np.ndarray:
    """The inverse DFT of ``R`` on a ``region`` x ``region`` grid of step 1/``factor`` starting at
    ``offsets`` (rows, cols) in pixels, by two matrix products (Guizar-Sicairos et al. 2008)."""
    H, W = R.shape
    ky = np.fft.ifftshift(np.arange(H) - H // 2)
    kx = np.fft.ifftshift(np.arange(W) - W // 2)
    ys = offsets[0] + np.arange(region) / factor
    xs = offsets[1] + np.arange(region) / factor
    Ey = np.exp(2j * np.pi * np.outer(ys, ky) / H)  # (region, H)
    Ex = np.exp(2j * np.pi * np.outer(kx, xs) / W)  # (W, region)
    return Ey @ R @ Ex


def image_shift(a_rgb: np.ndarray, b_rgb: np.ndarray, upsample: int = 100) -> dict:
    """Sub-pixel translation (x, y) of ``b`` against ``a`` and the luma PSNR: how far two images
    of the same eye (or the two eyes of a rectified pair, where y must be 0) are apart.

    The luma cross-correlation (FFT, Hanning window, ``cv2.phaseCorrelate``'s sign convention:
    ``b(x) = a(x - shift)``), its peak located to 1/``upsample`` px with an upsampled DFT
    (Guizar-Sicairos et al. 2008). Measured on release frames shifted by a known amount, it is
    within 0.01-0.02 px for Fourier and cubic shifts up to 0.3 px. ``cv2.phaseCorrelate``'s own
    sub-pixel estimate (whitened spectrum, 5x5 centroid) is biased towards whole pixels: it
    reports 0.006 px for a 0.1 px Fourier shift and 0.05 px for 0.3 px, too coarse for a 0.1 px
    gate.
    """
    import cv2

    a = cv2.cvtColor(a_rgb, cv2.COLOR_RGB2GRAY).astype(np.float64)
    b = cv2.cvtColor(b_rgb, cv2.COLOR_RGB2GRAY).astype(np.float64)
    win = cv2.createHanningWindow(a.shape[::-1], cv2.CV_64F)
    R = np.fft.fft2((b - b.mean()) * win) * np.conj(np.fft.fft2((a - a.mean()) * win))
    corr = np.fft.ifft2(R).real
    H, W = corr.shape
    py, px = np.unravel_index(int(np.argmax(corr)), corr.shape)
    coarse = np.array(
        [py if py <= H // 2 else py - H, px if px <= W // 2 else px - W], dtype=float
    )
    region = int(np.ceil(1.5 * upsample)) | 1
    start = coarse - (region // 2) / upsample
    up = _upsampled_dft(R, region, upsample, start).real
    uy, ux = np.unravel_index(int(np.argmax(up)), up.shape)
    dy, dx = start + np.array([uy, ux]) / upsample
    mse = float(np.mean((a - b) ** 2))
    return {
        "shift_px": [round(float(dx), 3), round(float(dy), 3)],
        "psnr_db": round(99.0 if mse == 0 else 10 * np.log10(255.0**2 / mse), 2),
    }


def vertical_disparity(
    left_rgb: np.ndarray,
    right_rgb: np.ndarray,
    max_disp_px: float = 250.0,
    max_dy_px: float = 6.0,
    min_matches: int = 20,
) -> Optional[dict]:
    """Residual vertical disparity of a rectified pair: the median of y_right - y_left over SIFT
    matches (Lowe ratio 0.7, |dx| <= ``max_disp_px``, |dy| <= ``max_dy_px``), or None with fewer
    than ``min_matches``. 0 for a perfect rectification.

    Local features, so unlike a whole-image correlation it is not fooled by the horizontal
    disparity changing across the image (a slanted table shears the right eye against the left,
    which a global correlation reads as a vertical shift: up to 4.6 px on a pair whose features
    agree to 0.1 px).
    """
    import cv2

    g1 = cv2.cvtColor(left_rgb, cv2.COLOR_RGB2GRAY)
    g2 = cv2.cvtColor(right_rgb, cv2.COLOR_RGB2GRAY)
    sift = cv2.SIFT_create(nfeatures=4000)
    k1, d1 = sift.detectAndCompute(g1, None)
    k2, d2 = sift.detectAndCompute(g2, None)
    if d1 is None or d2 is None or len(k1) < 2 or len(k2) < 2:
        return None
    dys = []
    for m in cv2.BFMatcher().knnMatch(d1, d2, k=2):
        if len(m) < 2 or m[0].distance > 0.7 * m[1].distance:
            continue
        (x1, y1), (x2, y2) = k1[m[0].queryIdx].pt, k2[m[0].trainIdx].pt
        if abs(x2 - x1) <= max_disp_px and abs(y2 - y1) <= max_dy_px:
            dys.append(y2 - y1)
    if len(dys) < min_matches:
        return None
    d = np.asarray(dys)
    return {
        "dy_px": round(float(np.median(d)), 3),
        "matches": int(len(d)),
        "iqr_px": round(float(np.percentile(d, 75) - np.percentile(d, 25)), 3),
    }


def summarize_vertical_disparity(per_frame: Dict[int, Optional[dict]]) -> dict:
    """Median over frames of :func:`vertical_disparity` (frames without enough matches skipped)."""
    ok = {i: v for i, v in per_frame.items() if v}
    return {
        "dy_px": round(float(np.median([v["dy_px"] for v in ok.values()])), 3)
        if ok
        else None,
        "frames": {str(i): v["dy_px"] for i, v in ok.items()},
        "matches": int(sum(v["matches"] for v in ok.values())),
        "what": "left vs right eye as encoded: median of y_right - y_left over SIFT "
        "matches (raiden.dataset.depth.vertical_disparity), median over frames; 0 for a "
        "perfect rectification",
    }


def textured(rgb: np.ndarray, min_std: float = 4.0) -> bool:
    """Enough luma texture for :func:`image_shift` to mean something (black, blank or flat frames
    give an arbitrary peak): std of the luma on an 8x subsample >= ``min_std`` grey levels."""
    sub = rgb[::8, ::8].astype(np.float32)
    y = 0.2126 * sub[..., 0] + 0.7152 * sub[..., 1] + 0.0722 * sub[..., 2]
    return bool(y.std() >= min_std)


def summarize_shifts(checks: List[dict], what: str) -> Optional[dict]:
    """``frames_checked``, ``max_abs_shift_px`` [x, y], ``mean_psnr_db`` of :func:`image_shift` results."""
    if not checks:
        return None
    s = np.array([c["shift_px"] for c in checks])
    return {
        "frames_checked": len(checks),
        "max_abs_shift_px": [round(float(x), 3) for x in np.abs(s).max(axis=0)],
        "mean_psnr_db": round(float(np.mean([c["psnr_db"] for c in checks])), 2),
        "what": what,
    }


# ── units and resolution ──────────────────────────────────────────────────────


def to_mm(
    depth_m: np.ndarray,
    valid_range_mm: Sequence[int] = DEFAULT_VALID_RANGE_MM,
) -> np.ndarray:
    """float metres -> uint16 mm (nearest), 0 outside ``valid_range_mm`` / non-finite (no saturation)."""
    lo, hi = int(valid_range_mm[0]), int(valid_range_mm[1])
    if not 1 <= lo <= hi <= UINT16_MAX:
        raise ValueError(
            f"valid_range_mm must satisfy 1 <= lo <= hi <= 65535, got {lo, hi}"
        )
    with np.errstate(invalid="ignore", over="ignore"):
        # float32 is exact to well below 0.01 mm over 0..65.535 m; NaN / inf fail the range test
        mm = np.rint(np.asarray(depth_m, dtype=np.float32) * np.float32(1000.0))
        ok = (mm >= lo) & (mm <= hi)
    return np.where(ok, mm, np.float32(0)).astype(np.uint16)


def to_m(depth_mm: np.ndarray, invalid: float = np.nan) -> np.ndarray:
    """uint16 mm -> float32 metres; 0 (invalid) becomes ``invalid`` (NaN by default)."""
    d = np.asarray(depth_mm)
    out = d.astype(np.float32) / np.float32(1000.0)
    if invalid != 0:
        out[d == 0] = invalid
    return out


def downsample(depth_mm: np.ndarray, factor: int) -> np.ndarray:
    """Nearest-neighbour subsampling: pixel (r, c) of the result is pixel (f r, f c) of the input."""
    if factor == 1:
        return depth_mm
    return np.ascontiguousarray(depth_mm[::factor, ::factor])


def scaled_intrinsics(K: dict, factor: int) -> dict:
    """K of a ``factor``-subsampled pixel grid (pixel centres at integers): K / factor exactly."""
    return {k: float(K[k]) / factor for k in ("fx", "fy", "cx", "cy")}


def K_matrix(k: dict) -> np.ndarray:
    return np.array(
        [[k["fx"], 0.0, k["cx"]], [0.0, k["fy"], k["cy"]], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def rotate_180_intrinsics(k: dict, width: int, height: int) -> dict:
    """K of an image rotated by 180 degrees (u -> W-1-u, v -> H-1-v)."""
    return {
        "fx": float(k["fx"]),
        "fy": float(k["fy"]),
        "cx": float(width - 1 - k["cx"]),
        "cy": float(height - 1 - k["cy"]),
    }


# ── geometry ──────────────────────────────────────────────────────────────────


def backproject(
    depth_m: np.ndarray,
    K: np.ndarray,
    T_world_from_cam: Optional[np.ndarray] = None,
    stride: int = 1,
) -> Tuple[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    """Points (M, 3) float32 of the valid pixels (camera frame, or world with ``T_world_from_cam``).

    ``depth_m`` is metres with 0 or NaN for invalid; OpenCV camera axes. Also returns the
    (rows, cols) of the points, to look up colours.
    """
    H, W = depth_m.shape
    v, u = np.mgrid[0:H:stride, 0:W:stride]
    z = depth_m[v, u].astype(np.float64)
    ok = np.isfinite(z) & (z > 0)
    v, u, z = v[ok], u[ok], z[ok]
    x = (u - K[0, 2]) / K[0, 0] * z
    y = (v - K[1, 2]) / K[1, 1] * z
    P = np.stack([x, y, z], axis=-1)
    if T_world_from_cam is not None:
        T = np.asarray(T_world_from_cam, dtype=np.float64)
        P = P @ T[:3, :3].T + T[:3, 3]
    return P.astype(np.float32), (v, u)


def colorize(
    depth_mm: np.ndarray, lo_mm: Optional[float] = None, hi_mm: Optional[float] = None
) -> np.ndarray:
    """BGR uint8 turbo colour map of a uint16 mm frame (near = red, far = blue; invalid black)."""
    import cv2

    d = depth_mm.astype(np.float32)
    ok = depth_mm > 0
    if lo_mm is None or hi_mm is None:
        vals = d[ok]
        lo_mm = float(np.percentile(vals, 2)) if vals.size else 0.0
        hi_mm = float(np.percentile(vals, 98)) if vals.size else 1.0
    x = np.clip((d - lo_mm) / max(hi_mm - lo_mm, 1.0), 0, 1)
    img = cv2.applyColorMap((255 * (1 - x)).astype(np.uint8), cv2.COLORMAP_TURBO)
    img[~ok] = 0
    return img


__all__ = [
    "CLIP_POLICY",
    "DEFAULT_VALID_RANGE_MM",
    "RESOLUTIONS",
    "K_matrix",
    "backproject",
    "colorize",
    "downsample",
    "image_shift",
    "pair_for_matching",
    "rotate_180_intrinsics",
    "scaled_intrinsics",
    "summarize_shifts",
    "summarize_vertical_disparity",
    "textured",
    "to_m",
    "to_mm",
    "upright",
    "vertical_disparity",
]
