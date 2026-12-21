"""Video I/O of the converted datasets, on PyAV.

* :class:`VideoWriter` encodes RGB frames with a preset from :mod:`raiden.dataset.spec`: constant
  30 fps, pts = frame index, keyframe every ``g`` frames, no B-frames, colour tagged
  (``spec.COLOR``).
* :func:`probe` reads frame count, pts, keyframes and tags from the container, without decoding.
* :class:`VideoReader` decodes sequentially or at random frame indices (seek to the previous
  keyframe, decode forward), as RGB.
* :func:`concat_copy` joins episodes into one file by stream copy, with exact pts offsets
  (LeRobot v3).

PyAV is imported lazily: ``uv pip install av`` (its wheels ship SVT-AV1, x264, dav1d and FFV1).
"""

from __future__ import annotations

import fractions
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Union

import numpy as np

from raiden.dataset import spec

# AVCOL_* values (libavutil/pixfmt.h). bt601 = SMPTE 170M, what swscale (ffmpeg's RGB->YUV)
# assumes for untagged video.
COLOR_TAGS: Dict[str, Dict[str, int]] = {
    "bt709": {"colorspace": 1, "color_primaries": 1, "color_trc": 1, "color_range": 1},
    "bt601": {"colorspace": 6, "color_primaries": 6, "color_trc": 6, "color_range": 1},
}
_COLORSPACE_NAMES = {1: "bt709", 5: "bt470bg", 6: "bt601", 2: "unspecified", 0: "rgb"}


def require_av():
    # SVT-AV1 prints its configuration per stream at info level; keep warnings and errors
    os.environ.setdefault("SVT_LOG", "2")
    try:
        import av
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise ImportError(
            "raiden.dataset needs PyAV: `uv pip install av` (PyAV >= 14; its wheels ship "
            "SVT-AV1, x264, dav1d and FFV1)"
        ) from e
    return av


def av_versions() -> dict:
    av = require_av()
    out = {"pyav": av.__version__}
    info = getattr(av, "ffmpeg_version_info", None)
    if info:
        out["ffmpeg"] = str(info)
    return out


def resolve_preset(preset: Union[str, dict], crf: Optional[int] = None) -> dict:
    """A preset dict by name (``av1``/``h264``) or as given, with an optional CRF override."""
    if isinstance(preset, str):
        if preset not in spec.RGB_PRESETS:
            raise ValueError(
                f"unknown RGB preset {preset!r}; one of {sorted(spec.RGB_PRESETS)}"
            )
        p = {**spec.RGB_PRESETS[preset], "name": preset}
    else:
        p = dict(preset)
    p["options"] = dict(p.get("options", {}))
    if crf is not None:
        p["options"]["crf"] = str(int(crf))
    return p


def preset_record(preset: dict, color: Optional[str]) -> dict:
    """The record of a stream written with ``preset`` (meta/raiden/episodes.jsonl)."""
    return {
        "codec": preset["codec_name"],
        "encoder": preset["codec"],
        "pix_fmt": preset["pix_fmt"],
        "g": preset["g"],
        "options": dict(preset["options"]),
        "color": color,
        "fps": spec.FPS,
    }


# ── probe ─────────────────────────────────────────────────────────────────────


@dataclass
class VideoInfo:
    path: str
    codec: str
    width: int
    height: int
    pix_fmt: str
    num_frames: int
    time_base: fractions.Fraction
    frame_ticks: Optional[int]  # pts ticks per frame when constant, else None
    pts: np.ndarray  # sorted presentation timestamps, in time_base ticks
    keyframes: np.ndarray  # frame indices of keyframes
    has_b_frames: bool  # some packet with pts != dts
    colorspace: str
    color_range: int
    size_bytes: int
    extradata: bytes = field(repr=False, default=b"")

    @property
    def cfr_exact(self) -> bool:
        """pts of frame i == i * frame_ticks, starting at 0."""
        if self.frame_ticks is None or not len(self.pts):
            return False
        return bool(
            np.array_equal(self.pts, np.arange(len(self.pts)) * self.frame_ticks)
        )

    def pts_match_frames(self, fps: int = spec.FPS, tol_s: float = 0.6e-3) -> bool:
        """pts of frame i is i/fps within ``tol_s`` (Matroska stores ms: depth .mkv files)."""
        if not len(self.pts):
            return False
        t = self.pts.astype(np.float64) * float(self.time_base)
        return bool(np.abs(t - np.arange(len(t)) / fps).max() <= tol_s)

    @property
    def max_gop(self) -> int:
        if not len(self.keyframes):
            return self.num_frames
        edges = np.append(self.keyframes, self.num_frames)
        return int(np.diff(edges).max())

    def as_record(self) -> dict:
        return {
            "codec": self.codec,
            "width": self.width,
            "height": self.height,
            "pix_fmt": self.pix_fmt,
            "frames": self.num_frames,
            "max_gop": self.max_gop,
            "b_frames": self.has_b_frames,
            "colorspace": self.colorspace,
        }


def probe(path: Union[str, Path]) -> VideoInfo:
    """Demux every packet of the first video stream (no decode)."""
    av = require_av()
    path = Path(path)
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        cc = s.codec_context
        pts, kf, bframes = [], [], False
        for p in c.demux(s):
            if p.pts is None:
                continue
            pts.append(int(p.pts))
            kf.append(bool(p.is_keyframe))
            if p.dts is not None and p.dts != p.pts:
                bframes = True
        order = np.argsort(pts, kind="stable")
        pts_a = np.asarray(pts, dtype=np.int64)[order]
        kf_a = np.asarray(kf, dtype=bool)[order]
        tb = s.time_base or fractions.Fraction(1, spec.FPS)
        ticks = None
        rate = s.average_rate or s.base_rate or spec.FPS
        per = tb.denominator / (tb.numerator * fractions.Fraction(rate))
        if per.denominator == 1:
            ticks = int(per)
        cs = getattr(cc, "colorspace", 2)
        return VideoInfo(
            path=str(path),
            codec=cc.codec.canonical_name,
            width=int(cc.width),
            height=int(cc.height),
            pix_fmt=str(cc.pix_fmt) if cc.pix_fmt else "",
            num_frames=len(pts_a),
            time_base=tb,
            frame_ticks=ticks,
            pts=pts_a,
            keyframes=np.flatnonzero(kf_a),
            has_b_frames=bframes,
            colorspace=_COLORSPACE_NAMES.get(int(cs), str(cs)),
            color_range=int(getattr(cc, "color_range", 0) or 0),
            size_bytes=path.stat().st_size,
            extradata=bytes(cc.extradata or b""),
        )


# ── encode ────────────────────────────────────────────────────────────────────


class VideoWriter:
    """Encode frames to ``path`` with a preset; pts = frame index at ``fps``.

    ``color``: the RGB -> YUV matrix (tv range) the frames are converted with and the stream is
    tagged as: ``bt601`` (the default, :data:`raiden.dataset.spec.COLOR`) or ``bt709``.
    """

    def __init__(
        self,
        path: Union[str, Path],
        width: int,
        height: int,
        preset: Union[str, dict] = spec.DEFAULT_RGB_CODEC,
        crf: Optional[int] = None,
        color: Optional[str] = spec.COLOR,
        fps: int = spec.FPS,
        threads: int = 0,
    ):
        av = require_av()
        self._av = av
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.preset = resolve_preset(preset, crf)
        self.color = color
        self.fps = fps
        self.width, self.height = int(width), int(height)
        opts = {"movflags": "+faststart"} if self.path.suffix == ".mp4" else {}
        self._out = av.open(str(self.path), "w", options=opts)
        st = self._out.add_stream(
            self.preset["codec"], rate=fps, options=dict(self.preset["options"])
        )
        st.width, st.height = self.width, self.height
        st.pix_fmt = self.preset["pix_fmt"]
        cc = st.codec_context
        cc.time_base = fractions.Fraction(1, fps)
        cc.gop_size = int(self.preset.get("g", 30))
        if self.preset["codec"] in ("libx264",):
            cc.max_b_frames = 0
        if threads:
            cc.thread_count = threads
        if color:
            for k, v in COLOR_TAGS[color].items():
                setattr(cc, k, v)
        self._stream = st
        self.n = 0

    def _encode(self, frame) -> None:
        frame.pts = self.n
        frame.time_base = fractions.Fraction(1, self.fps)
        for p in self._stream.encode(frame):
            self._out.mux(p)
        self.n += 1

    def write_rgb(self, rgb: np.ndarray) -> None:
        """One HxWx3 uint8 RGB frame."""
        if rgb.shape[:2] != (self.height, self.width):
            raise ValueError(
                f"{self.path.name}: frame {rgb.shape[:2]} != stream {(self.height, self.width)}"
            )
        f = self._av.VideoFrame.from_ndarray(np.ascontiguousarray(rgb), format="rgb24")
        cs = COLOR_TAGS.get(self.color or spec.COLOR)
        f = f.reformat(
            format=self.preset["pix_fmt"],
            dst_colorspace=cs["colorspace"],
            dst_color_range=cs["color_range"],
        )
        self._encode(f)

    def write_frame(self, frame) -> None:
        """A decoded av.VideoFrame (YUV), re-timestamped; converted only if the pix_fmt differs."""
        if frame.format.name != self.preset["pix_fmt"]:
            frame = frame.reformat(format=self.preset["pix_fmt"])
        if self.color:
            frame.colorspace = COLOR_TAGS[self.color]["colorspace"]
            frame.color_range = COLOR_TAGS[self.color]["color_range"]
        self._encode(frame)

    def close(self) -> int:
        for p in self._stream.encode(None):
            self._out.mux(p)
        self._out.close()
        return self.n

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        if exc[0] is None:
            self.close()
        else:
            try:
                self._out.close()
            finally:
                self.path.unlink(missing_ok=True)


@dataclass
class FrameStats:
    """Per-frame luma statistics collected while encoding (cheap RGB quality checks)."""

    mean: List[float] = field(default_factory=list)
    std: List[float] = field(default_factory=list)

    def add_y(self, y: np.ndarray) -> None:
        sub = y[::8, ::8].astype(np.float32)
        self.mean.append(float(sub.mean()))
        self.std.append(float(sub.std()))

    def add_rgb(self, rgb: np.ndarray) -> None:
        sub = rgb[::8, ::8].astype(np.float32)
        y = 0.2126 * sub[..., 0] + 0.7152 * sub[..., 1] + 0.0722 * sub[..., 2]
        self.mean.append(float(y.mean()))
        self.std.append(float(y.std()))

    def ok(self) -> np.ndarray:
        """False for black or flat (frozen grey / blank) frames."""
        m, s = np.asarray(self.mean), np.asarray(self.std)
        return ~((m < 12.0) | (s < 1.5))


# ── decode ────────────────────────────────────────────────────────────────────


class VideoReader:
    """Frame-indexed access to one video file.

    ``get(i)`` decodes sequentially when ``i`` is the next frame and otherwise seeks to the keyframe
    at or before frame ``i`` and decodes forward (at most ``g - 1`` extra frames). Frames come back
    as HxWx3 uint8 RGB (colour tags honoured; untagged = BT.601 like ffmpeg) or, for gray16 streams,
    HxW uint16.
    """

    def __init__(self, path: Union[str, Path], threads: int = 0):
        av = require_av()
        self.path = Path(path)
        self.info = probe(self.path)
        self._pts = self.info.pts
        self._index = {int(p): i for i, p in enumerate(self._pts)}
        self._c = av.open(str(self.path))
        self._s = self._c.streams.video[0]
        self._s.thread_type = "AUTO"
        if threads:
            self._s.codec_context.thread_count = threads
        self._gray = self.info.pix_fmt.startswith("gray")
        self._it: Optional[Iterator] = None
        self._next = 0

    def __len__(self) -> int:
        return self.info.num_frames

    def _convert(self, frame) -> np.ndarray:
        if self._gray:
            return frame.to_ndarray()
        return frame.to_ndarray(format="rgb24")

    def _decode_iter(self) -> Iterator:
        for frame in self._c.decode(self._s):
            yield frame

    def get(self, i: int) -> np.ndarray:
        n = self.info.num_frames
        if i < 0:
            i += n
        if not 0 <= i < n:
            raise IndexError(f"{self.path.name}: frame {i} out of range [0, {n})")
        if self._it is None or i != self._next:
            target = int(self._pts[i])
            self._c.seek(target, stream=self._s, backward=True, any_frame=False)
            self._it = self._decode_iter()
            for frame in self._it:
                if frame.pts is not None and frame.pts >= target:
                    break
            else:
                raise RuntimeError(f"{self.path.name}: could not decode frame {i}")
        else:
            frame = next(self._it)
        got = self._index.get(int(frame.pts))
        if got != i:
            raise RuntimeError(
                f"{self.path.name}: wanted frame {i}, decoded pts {frame.pts} (frame {got})"
            )
        self._next = i + 1
        return self._convert(frame)

    def __iter__(self) -> Iterator[np.ndarray]:
        for i in range(len(self)):
            yield self.get(i)

    def close(self) -> None:
        self._c.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def iter_frames(path: Union[str, Path], fmt: str = "rgb24") -> Iterator[np.ndarray]:
    """Decode a whole file sequentially."""
    av = require_av()
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        s.thread_type = "AUTO"
        for frame in c.decode(s):
            yield frame.to_ndarray() if fmt == "raw" else frame.to_ndarray(format=fmt)


# ── stream-copy concatenation ────────────────────────────────────────────────


class ConcatError(RuntimeError):
    pass


def concat_copy(
    inputs: Sequence[Union[str, Path]],
    dst: Union[str, Path],
    infos: Optional[Sequence[VideoInfo]] = None,
) -> List[tuple]:
    """Concatenate files with identical streams by stream copy; returns (from_s, to_s) per input.

    Every input must start at pts 0 with exact constant-rate pts and no B-frames (what
    :class:`VideoWriter` produces). Packets are re-timed by exact integer offsets, so frame k of
    the output has pts k/fps (the LeRobot v3 decoder checks this to 1e-4 s).
    """
    av = require_av()
    inputs = [Path(p) for p in inputs]
    infos = list(infos) if infos is not None else [probe(p) for p in inputs]
    ref = infos[0]
    for inf in infos:
        if (inf.codec, inf.width, inf.height, inf.pix_fmt) != (
            ref.codec,
            ref.width,
            ref.height,
            ref.pix_fmt,
        ):
            raise ConcatError(f"{inf.path}: stream differs from {ref.path}")
        if inf.extradata != ref.extradata:
            raise ConcatError(f"{inf.path}: codec extradata differs from {ref.path}")
        if inf.has_b_frames or not inf.cfr_exact or inf.time_base != ref.time_base:
            raise ConcatError(
                f"{inf.path}: needs pts = i/fps from 0 and no B-frames for stream copy"
            )
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".partial.mp4")
    spans = []
    ticks = ref.frame_ticks
    offset = 0
    with av.open(str(tmp), "w", options={"movflags": "+faststart"}) as out:
        ost = None
        for path, inf in zip(inputs, infos):
            with av.open(str(path)) as c:
                s = c.streams.video[0]
                if ost is None:
                    ost = out.add_stream_from_template(template=s, opaque=True)
                    ost.time_base = s.time_base
                for p in c.demux(s):
                    if p.dts is None:
                        continue
                    p.pts += offset
                    p.dts += offset
                    p.stream = ost
                    out.mux(p)
            tb = inf.time_base  # seconds per tick
            spans.append(
                (float(offset * tb), float((offset + inf.num_frames * ticks) * tb))
            )
            offset += inf.num_frames * ticks
    tmp.replace(dst)
    return spans
