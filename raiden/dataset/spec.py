"""Names, conventions and codec presets of the datasets ``rd convert`` writes.

Everything the converter, the LeRobot writer, the check and the readers must agree on lives here,
so the docs (docs/guide/conversion.md) and the code have one source.
"""

from __future__ import annotations

from typing import Dict, List

FPS = 30
WORLD_FRAME = "left_arm_base"
EE_SITE = "grasp_site"
FLANGE_BODY = "link_6"
#: the kinematic chain every pose is computed with (= raiden.calibration.joint_offsets.RAIDEN_FK_MODEL)
FK_MODEL = "i2rt_yam_linear_4310"

#: preferred camera order; recordings may carry a subset (or extra cameras, appended after these)
CAMERA_ORDER = ("ego_camera", "scene_camera", "left_wrist_camera", "right_wrist_camera")
#: reference camera for the frame grid when present (else the first camera)
REFERENCE_CAMERA = "ego_camera"

ARM_JOINTS = [f"joint_{i}" for i in range(1, 7)]
JOINT_NAMES: List[str] = (
    [f"left_{j}" for j in ARM_JOINTS]
    + ["left_gripper"]
    + [f"right_{j}" for j in ARM_JOINTS]
    + ["right_gripper"]
)
LEADER_NAMES: List[str] = [f"left_{j}" for j in ARM_JOINTS] + [
    f"right_{j}" for j in ARM_JOINTS
]
_POSE12 = ["x", "y", "z"] + [f"r{r}{c}" for r in range(3) for c in range(3)]
EE_NAMES: List[str] = [f"left_{p}" for p in _POSE12] + [f"right_{p}" for p in _POSE12]
EXTRINSIC_NAMES: List[str] = [f"T{r}{c}" for r in range(4) for c in range(4)]

# ── video ─────────────────────────────────────────────────────────────────────
# A preset fixes everything that affects the bitstream, so the episodes of a dataset can be
# concatenated by stream copy (LeRobot v3). ``g`` is the keyframe interval: a random seek decodes
# at most g-1 frames. No B-frames / closed GOPs: pts == dts, frame i has pts i/fps exactly.
RGB_PRESETS: Dict[str, dict] = {
    # the release's: ~2.8 GB/h for 4 cameras, ~45 dB vs. the decoded source
    "av1": {
        "codec": "libsvtav1",
        "codec_name": "av1",
        "pix_fmt": "yuv420p",
        "g": 30,
        "options": {"preset": "6", "crf": "26", "svtav1-params": "irefresh-type=2"},
    },
    # plays everywhere (incl. older Safari), ~2x the bytes of av1
    "h264": {
        "codec": "libx264",
        "codec_name": "h264",
        "pix_fmt": "yuv420p",
        "g": 30,
        "options": {
            "crf": "18",
            "preset": "medium",
            "x264-params": "keyint=30:min-keyint=30:scenecut=0:bframes=0:open-gop=0",
        },
    },
}
DEFAULT_RGB_CODEC = "av1"

#: the RGB -> YUV matrix every video is encoded with and tagged as (decided 2026-12-16: BT.601,
#: i.e. SMPTE 170M, limited range). Decoders that ignore the tags (PyAV 15, OpenCV, ffmpeg's
#: defaults) assume BT.601 for SD and HD alike, so BT.601 video decodes to the same colours
#: everywhere; BT.709 would be decoded with the wrong matrix by some of them.
COLOR = "bt601"
#: the matrices the converter can write (``ConvertOptions.color``; bt709 is kept for comparisons)
COLORS = ("bt601", "bt709")

#: largest |vertical shift| (px at full resolution) between an encoded eye and the decode it came
#: from: 0.2 px already costs measurable depth accuracy
STEREO_MAX_DY_PX = 0.1

COMMAND_INTERP = ("hold", "linear")
#: action = the last command at or before the frame time (what the controller was commanding)
DEFAULT_COMMAND_INTERP = "hold"


def sort_cameras(cameras) -> List[str]:
    known = [c for c in CAMERA_ORDER if c in cameras]
    return known + sorted(c for c in cameras if c not in CAMERA_ORDER)


def split_episode_id(episode_id: str) -> tuple[str, str]:
    """Validate both path components before staging, copying logs or downloading raw data."""
    task, _, recording = episode_id.partition("__")
    for part in (task, recording):
        if part in ("", ".", "..") or any(c in part for c in ("/", "\\", "\x00")):
            raise ValueError(f"invalid episode id: {episode_id!r}")
    return task, recording
