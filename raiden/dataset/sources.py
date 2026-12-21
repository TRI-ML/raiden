"""The recorded cameras of a raw recording, each decoded once (``rd convert``).

``rd record`` writes ``cameras/<name>.<ext>`` per camera:

* ``.svo2``: ZED (MCAP; H.264/H.265 stereo). Played back by the ZED SDK
  (:class:`raiden.cameras.zed.ZedCamera`), which rectifies both eyes; a grab gives the left and
  the right eye of the same decode and the capture time (``sl.TIME_REFERENCE.IMAGE``: Unix ns,
  the clock of ``robot_data.npz``).
* ``.bag``: RealSense, played back by pyrealsense2 (colour only; no right eye).
* any extension a package registers under the ``raiden.camera_formats`` entry points
  (:mod:`raiden.cameras.formats`), e.g. raiden-sim's ``.simcam`` (colour only).

:func:`open_stream` returns a :class:`CameraStream` for any of them; iterating it decodes the
file once, in recording order. Images stay as recorded (BGR, not rotated): the converter rotates
the upside-down cameras.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Optional, Union

import numpy as np

_SDK_RE = re.compile(rb'"ZED_SDK_version"\s*:\s*"([0-9][0-9.]*)"')


@dataclass
class Frame:
    timestamp_ns: (
        int  # capture time (Unix ns for ZED, RealSense with global time, raiden-sim)
    )
    left_bgr: np.ndarray  # HxWx3 uint8, the (rectified, for ZED) left eye as recorded
    right_bgr: Optional[np.ndarray] = (
        None  # the right eye of the same decode (ZED, stereo)
    )


class CameraStream:
    """One recorded camera. Subclasses: :class:`ZedStream`, :class:`PlaybackStream`, test fakes."""

    name: str
    path: Optional[Path] = None
    kind: str = "?"  # zed | realsense | <plugin extension>
    stereo: bool = False  # frames carry the right eye

    def intrinsics(self) -> dict:
        """``{fx, fy, cx, cy, width, height}`` of the left images as recorded (not rotated)."""
        raise NotImplementedError

    def stereo_calib(self) -> Optional[tuple]:
        """``(fx_px, baseline_m)`` of the rectified pair (stereo streams), else None."""
        return None

    def num_frames(self) -> Optional[int]:
        """Frames in the file when the reader knows without decoding, else None."""
        return None

    def __iter__(self) -> Iterator[Frame]:
        raise NotImplementedError

    def info(self) -> dict:
        """Provenance of the decode (reader, SDK, settings): what determines the pixels."""
        return {}

    def close(self) -> None:
        pass


class ZedStream(CameraStream):
    """A ZED SVO2, played back by the ZED SDK: rectified left (and right) eye per grab."""

    kind = "zed"

    def __init__(self, path: Union[str, Path], name: str, stereo: bool = True):
        from raiden.cameras.zed import ZedCamera

        self.path = Path(path)
        self.name = name
        self.stereo = bool(stereo)
        self._cam = ZedCamera.from_svo(name, self.path, compute_sdk_depth=False)
        ci = self._cam.get_camera_info()
        self._K = {k: ci[k] for k in ("fx", "fy", "cx", "cy", "width", "height")}
        self._model = ci.get("model")
        self._calib = self._cam.get_stereo_calib()
        self._n = int(self._cam.get_total_frames())

    def intrinsics(self) -> dict:
        return dict(self._K)

    def stereo_calib(self) -> Optional[tuple]:
        return tuple(self._calib)

    def num_frames(self) -> Optional[int]:
        return self._n

    def __iter__(self) -> Iterator[Frame]:
        cam = self._cam
        while cam.grab():
            fr = cam.get_frame()
            yield Frame(
                int(fr.timestamp_ns),
                fr.color,
                cam.get_right_color() if self.stereo else None,
            )

    def info(self) -> dict:
        return {
            "reader": "pyzed sl.Camera via raiden.cameras.zed.ZedCamera.from_svo",
            "views": "sl.VIEW.LEFT / sl.VIEW.RIGHT: rectified by the SDK, BGRA 8-bit -> BGR",
            "camera_model": self._model,
            "resolution": "as recorded",
            "svo_real_time_mode": False,
            "depth_mode": "NONE",
            # on (camera_disable_self_calib=False): it moves the rectification of the ZED 2i
            # pairs (taro ego: 0.25 px residual vertical disparity off, 0.1 px on)
            "self_calibration": "on (SDK default)",
            "playback_sdk": installed_sdk_version(),
        }

    def close(self) -> None:
        self._cam.close()


class PlaybackStream(CameraStream):
    """Any :class:`raiden.cameras.base.Camera` in playback mode (RealSense ``.bag``, plugins)."""

    def __init__(self, camera, path: Union[str, Path], name: str, kind: str):
        self._cam = camera
        self.path = Path(path)
        self.name = name
        self.kind = kind
        self.stereo = False
        ci = camera.get_camera_info() or {}
        self._info = dict(ci)
        self._K = {k: ci.get(k) for k in ("fx", "fy", "cx", "cy", "width", "height")}

    def intrinsics(self) -> dict:
        if any(v is None for v in self._K.values()):
            raise ValueError(f"{self.path}: the reader gives no intrinsics")
        return dict(self._K)

    def __iter__(self) -> Iterator[Frame]:
        while self._cam.grab():
            fr = self._cam.get_frame()
            yield Frame(int(fr.timestamp_ns), fr.color, None)

    def info(self) -> dict:
        out = {"reader": f"{type(self._cam).__module__}.{type(self._cam).__name__}"}
        dist = {
            k: self._info[k] for k in ("k1", "k2", "p1", "p2", "k3") if k in self._info
        }
        if dist:
            out["distortion"] = dist  # the colour images are not undistorted
        if self._info.get("model"):
            out["camera_model"] = self._info["model"]
        return out

    def close(self) -> None:
        self._cam.close()


def _realsense(path: Path, name: str, stereo: bool) -> CameraStream:
    from raiden.cameras.realsense import RealSenseCamera

    return PlaybackStream(RealSenseCamera.from_bag(name, path), path, name, "realsense")


def _openers() -> Dict[str, Callable[[Path, str, bool], CameraStream]]:
    from raiden.cameras.formats import playback_formats

    out: Dict[str, Callable[[Path, str, bool], CameraStream]] = {
        "svo2": lambda p, n, s: ZedStream(p, n, stereo=s),
        "bag": _realsense,
    }
    for ext, opener in playback_formats().items():
        out[ext] = lambda p, n, s, _o=opener, _e=ext: PlaybackStream(_o(n, p), p, n, _e)
    return out


def camera_files(raw_dir: Union[str, Path]) -> Dict[str, Path]:
    """``{camera name: cameras/<name>.<ext>}`` of a recording, for every readable format."""
    d = Path(raw_dir) / "cameras"
    if not d.is_dir():
        return {}
    known = set(_openers())
    out: Dict[str, Path] = {}
    for p in sorted(d.iterdir()):
        ext = p.suffix.lstrip(".")
        if ext in known and p.stem not in out:
            out[p.stem] = p
    return out


def open_stream(path: Union[str, Path], name: str, stereo: bool = True) -> CameraStream:
    """A :class:`CameraStream` for ``cameras/<name>.<ext>`` (``stereo``: ZED gives both eyes)."""
    path = Path(path)
    ext = path.suffix.lstrip(".")
    openers = _openers()
    if ext not in openers:
        raise ValueError(f"{path}: no reader for .{ext} (known: {sorted(openers)})")
    return openers[ext](path, name, stereo)


# ── provenance ────────────────────────────────────────────────────────────────


def sha256_file(path: Union[str, Path], bufsize: int = 1 << 20) -> str:
    """sha256 of a file, or of every file of a directory (raiden-sim's ``.simcam``) in order."""
    path = Path(path)
    h = hashlib.sha256()
    files = (
        [path] if path.is_file() else sorted(p for p in path.rglob("*") if p.is_file())
    )
    for f in files:
        if path.is_dir():
            h.update(f.relative_to(path).as_posix().encode() + b"\0")
        with open(f, "rb") as fh:
            for chunk in iter(lambda: fh.read(bufsize), b""):
                h.update(chunk)
    return h.hexdigest()


def manifest_sha256(raw_dir: Union[str, Path]) -> Optional[Dict[str, str]]:
    """``{relative path: sha256}`` of the raw ``manifest.json`` (uploaded recordings), or None."""
    p = Path(raw_dir) / "manifest.json"
    if not p.exists():
        return None
    out = {}
    for f in json.loads(p.read_text(encoding="utf-8")).get("files") or []:
        if isinstance(f, dict) and f.get("path") and isinstance(f.get("sha256"), str):
            out[f["path"]] = f["sha256"]
    return out


def svo_sdk_version(path: Union[str, Path], head_bytes: int = 8 << 20) -> Optional[str]:
    """The ZED SDK version that wrote an SVO2 (its MCAP header metadata), without the SDK."""
    with open(path, "rb") as f:
        m = _SDK_RE.search(f.read(head_bytes))
    return m.group(1).decode() if m else None


def version_tuple(v: Optional[str]) -> tuple:
    return tuple(int(x) for x in re.findall(r"\d+", v or "")[:3])


#: (recorded SDK >=, installed SDK <): SVO2s the older SDK cannot open. Seen 2026-12-09: SDK 5.0.5
#: reads SVO2s written by 5.2.3 but aborts the process ("stack smashing detected") on 5.3.0 ones.
_UNREADABLE = [((5, 3), (5, 3))]


def known_unreadable(recorded: tuple, installed: tuple) -> bool:
    """True when an SDK this old is known to crash on SVO2s this new (it kills the process)."""
    return any(
        tuple(recorded[:2]) >= rec and tuple(installed[:2]) < inst
        for rec, inst in _UNREADABLE
    )


def installed_sdk_version() -> Optional[str]:
    try:
        import pyzed.sl as sl
    except ImportError:
        return None
    try:
        return str(sl.Camera.get_sdk_version())
    except Exception:  # noqa: BLE001
        return None


def check_svo_readable(path: Union[str, Path]) -> None:
    """Refuse (instead of crashing the process) an SVO2 the installed ZED SDK cannot read."""
    rec, inst = svo_sdk_version(path), installed_sdk_version()
    if rec and inst and known_unreadable(version_tuple(rec), version_tuple(inst)):
        raise RuntimeError(
            f"{Path(path).name} was written by ZED SDK {rec}; the installed {inst} aborts the "
            "process on it ('stack smashing detected'). Use ZED SDK >= 5.3."
        )


__all__: List[str] = [
    "CameraStream",
    "Frame",
    "PlaybackStream",
    "ZedStream",
    "camera_files",
    "check_svo_readable",
    "installed_sdk_version",
    "known_unreadable",
    "manifest_sha256",
    "open_stream",
    "sha256_file",
    "svo_sdk_version",
    "version_tuple",
]
