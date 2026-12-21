#!/usr/bin/env python3
"""Command-line interface for Raiden teleoperation toolkit"""

import os
import sys

# MUJOCO_GL must be selected BEFORE mujoco is first imported. Several raiden
# imports below (recorder, robot.replay, robot.teleop, visualizer) pull mujoco
# transitively, so the per-script `setdefault` in the fidex calibration modules
# runs too late — mujoco would already have locked in the glfw backend, which
# needs an X11 display and dies on headless stations (russet) with
# "GLFWError: X11: The DISPLAY environment variable is missing". Default to EGL
# here; an explicit MUJOCO_GL in the environment still wins (setdefault).
# EGL is Linux-only; macOS offscreen rendering uses CGL.
if sys.platform == "darwin":
    os.environ.setdefault("MUJOCO_GL", "cgl")
else:
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import json
from dataclasses import dataclass, field
from typing import Annotated, List, Literal, Optional

import tyro

from raiden._config import (
    CALIBRATION_FILE,
    CALIBRATION_REFERENCE,
    CAMERA_CONFIG,
    FIDEX_CALIBRATION_POSES,
    HANDEYE_CALIBRATION_POSES,
    SPACEMOUSE_CONFIG,
    TACTILE_CONFIG,
    WEIGHTS_DIR,
    rig_file,
    rig_file_for_write,
)
from raiden.calibration.recorder import run_calibration_pose_recording
from raiden.calibration.runner import CalibrationRunner
from raiden.tactile.identify import DEFAULT_NAMES as DEFAULT_TACTILE_NAMES
from raiden.control import ControlMode, build_interface
from raiden.recorder import run_recording
from raiden.robot.replay import run_replay
from raiden.robot.teleop import run_bimanual_teleop
from raiden.utils import select_raw_tasks, select_recording


@dataclass
class TeleopCommand:
    """Start bimanual teleoperation with improved synchronization"""

    control: ControlMode = "leader"
    """Controller: leader (YAM teaching handles), spacemouse (EE velocity), gello
    (passive GELLO leaders), vr (VR hand controllers, EE pose) or viser (mouse
    gizmos in the backend's 3D view, with --sim)"""

    arms: Literal["bimanual", "single"] = "bimanual"
    """Which arms to use: both (bimanual) or left arm only (single)"""

    bilateral_kp: float = 0.0
    """Bilateral force feedback gain (default: 0.0 for no feedback)"""

    spacemouse_path_r: str = "/dev/hidraw7"
    """hidraw path for the right-arm SpaceMouse (spacemouse mode only)"""

    spacemouse_path_l: str = "/dev/hidraw6"
    """hidraw path for the left-arm SpaceMouse (spacemouse mode only)"""

    vel_scale: float = 0.07
    """Max translational speed in m/s at full deflection (spacemouse mode only)"""

    rot_scale: float = 0.8
    """Max rotational speed in rad/s at full deflection (spacemouse mode only)"""

    invert_rotation: bool = False
    """Negate all SpaceMouse rotation axes (spacemouse mode only)"""

    vr_source: str = "quest"
    """VR source to read the hand controllers from; python -m raiden.control.vr.source
    lists the installed ones (vr mode only)"""

    vr_scale: float = 1.0
    """Meters the gripper moves per meter of hand motion; rotation is always 1:1
    (vr mode only)"""

    visualize: bool = False
    """Live viewer (Rerun): camera panels with the robot CONTOUR OVERLAY
    (projected via the calibration — outline hugging the arms = calibration
    good) + joint plots. Add --3d for the 3D scene."""

    full_3d: Annotated[bool, tyro.conf.arg(name="3d")] = False
    """(--3d) With --visualize: also show the full 3D scene (depth
    pointclouds, robot mesh, camera frustums). Heavier: enables NEURAL depth
    on the ZEDs."""

    calibration_file: str = ""
    """Calibration JSON for the visualizer/overlay (default:
    ~/.config/raiden/calibration_results.json). e.g. --calibration-file ~/.config/raiden/cal_fidex.json."""

    viz_port: int = 9877
    """Web port for the Rerun viewer (default: 9877)"""

    viz_width: int = 320
    """Streamed camera panel width in px (aspect preserved). Higher = sharper
    panels, more bandwidth."""


@dataclass
class RecordCommand:
    """Record a demonstration with cameras and robot data"""

    control: ControlMode = "leader"
    """Controller: leader (YAM teaching handles), spacemouse (EE velocity), gello
    (passive GELLO leaders), vr (VR hand controllers, EE pose) or viser (mouse
    gizmos in the backend's 3D view, with --sim)"""

    task: str = ""
    """Task to record (a name in the recording database); empty: choose with fzf"""

    teacher: str = ""
    """Teacher recording (created if new); empty: choose with fzf"""

    data_dir: str = "data"
    """Root data directory (default: ./data); episodes go to <data_dir>/raw/<task>/"""

    autocal: bool = True
    """Refresh scene/ego extrinsics from the base boards at session start
    (~9s, cameras only, non-fatal). Use --no-autocal to skip."""

    visualize: bool = False
    """Stream camera panels with the robot contour overlay (calibration
    check, same as teleop) + joint plots. Add --3d for the 3D scene."""

    full_3d: Annotated[bool, tyro.conf.arg(name="3d")] = False
    """(--3d) With --visualize: also show the full 3D scene (robot mesh,
    camera frustums, point clouds)"""

    viz_width: int = 320
    """Streamed camera panel width in px (with --visualize)"""

    no_tactile: bool = False
    """Record without the tactile sensors even when
    ~/.config/raiden/tactile.json exists"""

    tactile_preview: bool = False
    """Show every tactile pad live in a window for the whole session (needs the
    opentac extra's matplotlib); the panels zero at each episode's start"""

    s3_bucket: Optional[str] = None
    """S3 bucket for uploads (default: RAIDEN_S3_BUCKET; accepts s3://bucket/prefix form)"""

    s3_prefix: Optional[str] = None
    """S3 base prefix; recordings go to <prefix>/raw/<task>/ (default: RAIDEN_S3_BASE_PREFIX, else demonstrations)"""

    spacemouse_path_r: str = "/dev/hidraw7"
    """hidraw path for the right-arm SpaceMouse (spacemouse mode only)"""

    spacemouse_path_l: str = "/dev/hidraw6"
    """hidraw path for the left-arm SpaceMouse (spacemouse mode only)"""

    vel_scale: float = 0.12
    """Max translational speed in m/s at full deflection (spacemouse mode only)"""

    rot_scale: float = 3.0
    """Max rotational speed in rad/s at full deflection (spacemouse mode only)"""

    invert_rotation: bool = False
    """Negate all SpaceMouse rotation axes (spacemouse mode only)"""

    vr_source: str = "quest"
    """VR source to read the hand controllers from; python -m raiden.control.vr.source
    lists the installed ones (vr mode only)"""

    vr_scale: float = 1.0
    """Meters the gripper moves per meter of hand motion; rotation is always 1:1
    (vr mode only)"""

    arms: Literal["bimanual", "single"] = "bimanual"
    """Which arms to use: both (bimanual) or left arm only (single)"""


@dataclass
class CalibrateGelloCommand:
    """Calibrate a passive GELLO leader: find joint offsets and save its config"""

    port: str
    """Dynamixel serial port, e.g. /dev/serial/by-id/usb-FTDI_...-port0"""

    nickname: Optional[str] = None
    """Device nickname (config saved to ~/.config/raiden/gello/<nickname>.json). If
    omitted, a starter-Pokémon name is suggested for confirmation"""

    side: Optional[Literal["left", "right"]] = None
    """If set, also assign this device to that arm in ~/.config/raiden/gello_teleop.json"""

    baudrate: int = 57600
    """Dynamixel baudrate (GELLO default: 57600)"""

    start_joints: tuple[float, float, float, float, float, float] = (0, 0, 0, 0, 0, 0)
    """The 6-DoF pose (radians) the GELLO is parked at during calibration (default:
    follower home = zeros)"""

    joint_signs: tuple[float, float, float, float, float, float] = (1, -1, -1, -1, 1, 1)
    """Per-joint sign (±1) of this GELLO. Default matches the standard build (joint 3
    flipped). Offsets are solved against these; pass your device's pattern if it
    differs"""


_CAN_BITRATE = 1000000


@dataclass
class ResetCanCommand:
    """Reset CAN interfaces (bring down then up)"""

    interfaces: List[str] = field(default_factory=list)
    """CAN interfaces to reset (default: all detected interfaces)"""


@dataclass
class MakeFfsOnnxCommand:
    """Export Fast Foundation Stereo model to ONNX (and optionally TensorRT engines)"""

    model_dir: Optional[str] = None
    """Path to .pth checkpoint (default: most recently modified *.pth in ~/.config/raiden/weights/)"""

    save_path: Optional[str] = None
    """Directory to write ONNX files and onnx.yaml (default: ~/.config/raiden/weights/onnx/)"""

    height: int = 448
    """ONNX input height in pixels, must be divisible by 32"""

    width: int = 640
    """ONNX input width in pixels, must be divisible by 32"""

    valid_iters: int = 8
    """Number of GRU update iterations during forward pass"""

    max_disp: int = 192
    """Max disparity for the geometry encoding volume"""

    build_engines: bool = False
    """After exporting ONNX, also compile TensorRT engines via the Python API"""


@dataclass
class MakeTriStereoEngineCommand:
    """Compile TRI Stereo TensorRT engine from ONNX model"""

    variant: Literal["c32", "c64"] = "c64"
    """Model variant"""

    onnx: Optional[str] = None
    """Input .onnx file (default: weights/tri_stereo/stereo_<variant>.onnx)"""

    engine: Optional[str] = None
    """Output .engine file (default: weights/tri_stereo/stereo_<variant>.engine)"""

    fp16: bool = True
    """Use FP16 precision"""


@dataclass
class AlignCommand:
    """Align the station to its reference configuration (`rd align`).

    Shows each camera's live feed with a grid where the boards should be
    (per the reference calibration) and the DETECTED board colored
    red -> green as the camera approaches the reference pose.
    Cameras only, no robots."""

    calibration_file: str = ""
    """Calibration to align against. Default: the blessed reference placement
    (calibration_reference.json), falling back to the last calibration."""

    pick: bool = False
    """Interactively pick (fzf) a collected task + episode and align against
    its calibration snapshot
    (<data_dir>/raw/<task>/<episode>/calibration_results.json)."""

    data_dir: str = "data"
    """Root data directory holding raw/<task> recordings (used with --pick)"""

    camera_config_file: str = CAMERA_CONFIG
    """Path to camera.json"""

    green_mm: float = 10.0
    """Translation tolerance for 'aligned' (mm)"""

    green_deg: float = 5.0
    """Rotation tolerance for 'aligned' (degrees)"""

    no_zoom: bool = False
    """Show full camera frames instead of zooming to the boards"""

    arms: bool = False
    """Station setup, step 1: show only the arm placement (worked from the
    left board: the left-right spacing to the right board, then its
    forward-back offset) against the reference, so the right arm can be placed
    before the cameras are aligned. The cameras only need to see both boards.
    Then run without --arms to align the cameras."""

    arms_mm: float = 5.0
    """Arm left-right spacing tolerance (mm)"""

    arms_fwd_mm: float = 10.0
    """Arm forward-back offset tolerance (mm)"""

    viz_port: int = 9877
    """Rerun web viewer port"""


@dataclass
class ConsoleCommand:
    pass


@dataclass
class ListDevicesCommand:
    pass


@dataclass
class ListTactileCommand:
    pass


@dataclass
class IdentifyTactileCommand:
    """Name each tactile device by pressing its pad, and save the names.

    Every board plugged in is opened, a baseline is taken with nothing touching
    the pads, then each pad is asked for in turn: press and hold it, and the one
    board that responds gets that name. The names go into tactile.json; its other
    settings are kept and the previous file is saved as tactile.json.bak.
    """

    names: List[str] = field(default_factory=lambda: list(DEFAULT_TACTILE_NAMES))
    """Pad names, in the order they are asked for; one per board plugged in.
    Arm first, then finger, both left or right as seen from behind the arm."""

    config_file: str = TACTILE_CONFIG
    """tactile.json to write"""

    min_counts: int = 400
    """A taxel counts as pressed this far above its baseline (ADC counts).
    Raise it if pads read as pressed when nobody touches them."""

    min_taxels: int = 10
    """A pad counts as pressed with at least this many pressed taxels"""

    no_viewer: bool = False
    """Do not open the live window that shows every pad while identifying"""


@dataclass
class RecordCalibrationPosesCommand:
    """Record robot poses for camera calibration.

    target selects which calibration flow the poses are for (and thus the
    default file they're written to, so the two flows never collide):
      - handeye : ChArUco hand-eye/scene poses -> calibration_poses.json
      - fidex   : fidex wrist-cal poses (replayed by `rd calibrate
                  --method=fidex`) -> wrist_calibration_poses.json
    """

    target: Literal["handeye", "fidex"] = "handeye"
    """Which calibration flow these poses feed (default: handeye)"""

    min_poses: int = 0
    """Minimum number of poses to record. 0 -> the target's default
    (handeye: 5, fidex: 1 — the wrist flow needs a single per-arm pose)."""

    output_file: str = ""
    """Path to save poses. Empty -> the target's default file
    (handeye: calibration_poses.json, fidex: wrist_calibration_poses.json)."""

    control: Literal["leader", "spacemouse"] = "leader"
    """Control mode: leader-follower arms or SpaceMouse EE velocity control"""

    spacemouse_path_r: str = "/dev/hidraw7"
    """hidraw path for the right-arm SpaceMouse (spacemouse mode only)"""

    spacemouse_path_l: str = "/dev/hidraw6"
    """hidraw path for the left-arm SpaceMouse (spacemouse mode only)"""

    vel_scale: float = 0.12
    """Max translational speed in m/s at full deflection (spacemouse mode only)"""

    rot_scale: float = 3.0
    """Max rotational speed in rad/s at full deflection (spacemouse mode only)"""

    invert_rotation: bool = False
    """Negate all SpaceMouse rotation axes (spacemouse mode only)"""


@dataclass
class CalibrateCommand:
    """Run camera calibration.

    method selects the calibration system:
      - handeye : original ChArUco hand-eye + scene calibration from
                  pre-recorded poses (calibrates ALL cameras in one run)
      - fidex   : fiducial-board scene/ego calibration, then wrist hand-eye.
                  The wrist stage replays recorded poses (see
                  `rd record_calibration_poses --target fidex`); if no
                  poses file is present it falls back to the manual 3-press flow.
    """

    method: Literal["handeye", "fidex"] = "fidex"
    """Calibration system to run (default: fidex fiducial boards; handeye =
    original ChArUco flow from recorded poses)"""

    poses_file: str = ""
    """Path to recorded poses. Empty -> the method's rig_config default
    (fidex_calibration_poses.json / handeye_calibration_poses.json)."""

    output_file: str = CALIBRATION_FILE
    """Path to save calibration results"""

    camera_config_file: str = CAMERA_CONFIG
    """Path to camera.json"""

    squares_x: int = 9
    """Number of squares along the X axis of the ChArUco board (default: 9)"""

    squares_y: int = 9
    """Number of squares along the Y axis of the ChArUco board (default: 9)"""

    square_length: float = 0.03
    """Checker square side length in metres (default: 0.03 = 30 mm)"""

    marker_length: float = 0.023
    """ArUco marker side length in metres (default: 0.023 = 23 mm)"""

    dictionary: str = "DICT_6X6_250"
    """ArUco dictionary (default: DICT_6X6_250)"""

    # ── fidex options (method=fidex/fidex_exo/fidex_wrist) ──────────────
    scene_cam_name: str = "scene_camera"
    """Scene-camera key in camera.json (fidex; ignored when auto_discover_scene_cams)"""

    auto_discover_scene_cams: bool = True
    """Calibrate every camera whose role=='scene' in camera.json (fidex_exo).
    russet's rig tags BOTH the fixed scene cam and the ego cam as role=scene,
    so this defaults on to calibrate both in one pass. Use
    --no-auto-discover-scene-cams to calibrate only --scene-cam-name."""

    resolution: Literal["HD720", "HD1080", "HD2K"] = "HD1080"
    """ZED resolution for fidex board detection (default HD1080)"""

    teleop: bool = True
    """Enable leader-follower teleop during fidex calibration (use --no-teleop for visual-only)"""

    vis_port: int = 9092
    """Rerun visualization port (fidex)"""

    margin: float = 0.7
    """Unused: the arm spacing comes from the calibration. Kept so existing
    command lines still parse (fidex only)."""

    update_reference: bool = False
    """Bless this calibration as the camera-placement REFERENCE (fidex only).
    Use after deliberately moving a camera; otherwise recalibrations are
    checked against the reference and large divergence asks for
    `rd align`."""

    update_wrists: bool = False
    """Also re-solve the wrist hand-eyes (fidex only). Off by default: the
    wrist mounts don't move, and the file's hand-eyes are kept. Use after
    remounting a wrist camera; with several poses in the poses file they are
    solved together."""

    arms: Literal["bimanual", "single"] = "bimanual"
    """Which follower arms are on the rig: both (bimanual) or left arm only
    (single). fidex only; single skips the right follower, its wrist
    hand-eye, and the right-in-left base transform."""

    dump_dir: str = ""
    """Save the raw capture (PNG frames per camera and wrist pose, plus
    capture.json with intrinsics and joint states) to this directory before
    solving, for offline diagnosis. fidex only; empty = don't save."""


@dataclass
class ConvertCommand:
    """Convert raw recordings to a LeRobot dataset (v3.0 by default, --format v2.1)"""

    out: str
    """Directory of the LeRobot dataset to write (new or empty)"""

    format: Literal["v3", "v2.1"] = "v3"
    """LeRobot codebase version: v3 (v3.0, the default) or v2.1 (openpi / pi0.5)"""

    data_dir: str = "data"
    """Root data directory (default: ./data); reads the recordings in <data_dir>/raw/<task>/"""

    task: Optional[List[str]] = None
    """Task(s) to convert, or 'all' (default: interactive selection)"""

    episodes: Optional[List[str]] = None
    """Only these recordings: folder names (0007), <task>/<folder> or episode ids"""

    cameras: Optional[List[str]] = None
    """Cameras to include (default: every camera of the first recording)"""

    stereo: bool = True
    """ZED cameras: also write the rectified right eye as observation.images.<cam>_right_eye"""

    include_failures: bool = False
    """Also convert the recordings not labelled success (failures, pending, unlabelled)"""

    robot_logs: bool = False
    """Also write the ~100 Hz robot logs and the frames' capture times (raiden/)"""

    jobs: int = 1
    """Recordings converted in parallel (processes)"""


@dataclass
class UploadCommand:
    """Upload local raw recordings to S3 (mirrors <data_dir>/raw/ layout)"""

    data_dir: str = "data"
    """Root data directory (default: ./data); uploads from <data_dir>/raw/<task>/"""

    bucket: Optional[str] = None
    """S3 bucket (default: RAIDEN_S3_BUCKET; accepts s3://bucket/prefix form)"""

    prefix: Optional[str] = None
    """S3 base prefix (default: RAIDEN_S3_BASE_PREFIX); recordings go to <base>/raw/<task>/"""


@dataclass
class ReplayCommand:
    """Replay recorded follower arm motion"""

    recording_dir: Optional[str] = None
    """Path to a recording episode directory (default: interactive fzf selector)"""

    arms: Literal["bimanual", "single"] = "bimanual"
    """Which arms to replay: both follower arms or left only"""

    speed: float = 1.0
    """Playback speed multiplier (default: 1.0 = real-time, 0.5 = half speed)"""

    stride: int = 1
    """Subsample every N-th frame (default: 1 = native rate, 3 = 10 Hz from 30 Hz frames)"""

    visualize: bool = False
    """Stream camera panels with the robot contour overlay (calibration
    check, same as teleop) + joint plots. Add --3d for the 3D scene."""

    full_3d: Annotated[bool, tyro.conf.arg(name="3d")] = False
    """(--3d) With --visualize: also show the full 3D scene (robot mesh,
    camera frustums, point clouds)"""

    source: Literal["raw", "lerobot"] = "raw"
    """Data source: 'raw' streams the joint commands of robot_data.npz (no IK); 'lerobot' an episode of a LeRobot dataset written by rd convert, its EE poses through IK"""

    repo: Optional[str] = None
    """With --source lerobot: the LeRobot dataset directory"""

    episode: Optional[str] = None
    """With --source lerobot: the episode_id or episode_index (default: interactive selection)"""


@dataclass
class VisualizeCommand:
    """Visualize an episode of a LeRobot dataset written by rd convert, in Rerun"""

    path: Optional[str] = None
    """The LeRobot dataset directory (rd convert --out)"""

    episode: Optional[str] = None
    """The episode_id or episode_index to show (default: interactive selection)"""

    save: Optional[str] = None
    """Write a Rerun recording (.rrd) instead of opening a viewer"""

    robot_model: bool = True
    """Draw the 3D robot model from the recorded joints (--no-robot-model to skip)"""

    right_eye: bool = False
    """Also show the right eye of the ZED cameras"""

    stride: int = 1
    """Log every N-th frame (default: 1)"""

    web: bool = False
    """Serve viewer over HTTP instead of spawning the native app (useful over SSH tunnel)"""

    web_port: int = 9090
    """HTTP port for the web viewer (default: 9090)"""


@dataclass
class ServeCommand:
    """Start the chiral policy server"""

    host: str = "0.0.0.0"
    """WebSocket host to bind to"""

    port: int = 8765
    """WebSocket port to listen on"""

    stereo_method: Literal["zed", "ffs", "tri_stereo", "tri_stereo_filtered"] = "zed"
    """Depth backend: 'zed' (SDK NEURAL_LIGHT), 'ffs' (Fast Foundation Stereo), or 'tri_stereo' (TRI Stereo; 'tri_stereo_filtered' = its filtered disp_sparse output)"""

    ffs_scale: float = 1.0
    """Input resize scale for FFS inference (e.g. 0.5 halves resolution for speed)"""

    ffs_iters: int = 8
    """FFS update iterations (range 4–32)"""

    tri_stereo_variant: Literal["c32", "c64"] = "c64"
    """TRI Stereo model variant: 'c64' (higher quality) or 'c32' (faster)"""

    max_joint_delta: float = 0.8
    """Maximum allowed joint delta per policy step in radians before server aborts"""

    action_type: Literal["joint", "ee_pose"] = "ee_pose"
    """Action space: 'joint' (14-D joint positions, left then right) or 'ee_pose' (20-D EE poses, IK solved on-the-fly)"""

    control_hz: float = 10.0
    """Action rate: each action is interpolated over one period (1/control_hz). Send actions at this rate."""

    record_dir: str = ""
    """Record the rollout into this directory in the rd record layout (cameras/<name>.svo2 + robot_data.npz), from the first reset until the server exits. Empty = no recording."""

    record_compression: Literal["h264", "h265", "lossless"] = "h264"
    """SVO2 codec for --record-dir (h264 uses the hardware encoder)"""

    no_depth: bool = False
    """Disable depth sensing on ZED cameras (faster, no NEURAL_LIGHT inference)"""

    resize_images: Optional[str] = "384x384"
    """Resize images to HxW before sending to the policy (default: '384x384'). Pass empty string to disable."""

    visualize: bool = False
    """Stream camera panels with the robot contour overlay (calibration
    check, same as teleop) + joint plots. Add --3d for the 3D scene."""

    full_3d: Annotated[bool, tyro.conf.arg(name="3d")] = False
    """(--3d) With --visualize: also show the full 3D scene (robot mesh,
    camera frustums, point clouds)"""

    camera_config_file: str = ""
    """Path to camera.json (default: ~/.config/raiden/camera.json)"""

    calibration_file: str = ""
    """Path to calibration_results.json (default: ~/.config/raiden/calibration_results.json)"""


def _load_spacemouse_config(path: str = SPACEMOUSE_CONFIG) -> dict:
    try:
        with open(path) as f:
            return json.load(f)
    except FileNotFoundError:
        return {}


def _resolve_spacemouse_paths(
    flag_r: Optional[str], flag_l: Optional[str]
) -> tuple[str, str]:
    """Pick the (right, left) SpaceMouse hidraw paths, newest info first.

    Precedence: explicit --spacemouse-path-* > live enumeration > spacemouse.json
    > the hardcoded fallback.

    Why live enumeration outranks the config file: /dev/hidrawN is assigned in
    plug order, so the numbers shuffle after any re-plug or reboot.  A stale
    literal (in a script, or in spacemouse.json) then points at a device that no
    longer exists and the run dies at startup.

    Enumeration cannot tell right from left (both report the same product
    string), so we take them in enumeration order and print what we picked.  If
    the arms respond swapped, pass the flags explicitly to override.
    """
    if flag_r and flag_l:
        return flag_r, flag_l

    detected: list = []
    try:
        from raiden.camera_utils import list_spacemice

        # list_spacemice() derives its path by splitting easyhid's description
        # on "|", which on this hardware yields e.g.
        # 'HIDDevice:\n    /dev/hidraw1' -- multi-line, with the real path on the
        # last line.  Extract the /dev/... token rather than trusting the field,
        # or we would hand a malformed path to the device open.
        import re as _re

        for m in list_spacemice():
            hit = _re.search(r"/dev/hidraw\d+", str(m.get("path", "")))
            if not hit:
                hit = _re.search(r"/dev/hidraw\d+", str(m.get("description", "")))
            if hit and hit.group(0) not in detected:
                detected.append(hit.group(0))
    except Exception:
        detected = []

    cfg = _load_spacemouse_config()
    path_r = flag_r
    path_l = flag_l

    if len(detected) >= 2:
        # Keep a configured path only if it is still actually present.
        cfg_r, cfg_l = cfg.get("path_r"), cfg.get("path_l")
        if cfg_r in detected and cfg_l in detected and cfg_r != cfg_l:
            auto_r, auto_l = cfg_r, cfg_l
            src = "spacemouse.json (verified present)"
        else:
            auto_r, auto_l = detected[0], detected[1]
            src = "live detection"
        path_r = path_r or auto_r
        path_l = path_l or auto_l
        print(f"  SpaceMouse paths from {src}: R={path_r}  L={path_l}")
        if len(detected) > 2:
            print(f"    (note: {len(detected)} pucks detected: {detected})")
        print("    (if the wrong arm responds, swap --spacemouse-path-r/-l)")
    else:
        path_r = path_r or cfg.get("path_r") or "/dev/hidraw7"
        path_l = path_l or cfg.get("path_l") or "/dev/hidraw6"
        if detected:
            print(
                f"  WARNING: only {len(detected)} SpaceMouse detected ({detected}); "
                f"falling back to R={path_r} L={path_l}"
            )
        else:
            print(
                f"  WARNING: no SpaceMouse detected; falling back to R={path_r} L={path_l}"
            )
        print(
            "    (check `rd list_devices` — a missing puck aborts intervention at startup)"
        )
    return path_r, path_l


def _pick_episode(repo: str, prompt: str) -> str:
    """fzf over a LeRobot dataset's episodes; returns the episode_index."""
    from raiden.dataset.reader import Repo
    from raiden.utils import fzf_select

    r = Repo(repo)
    labels = {
        f"{row['episode_index']:5d}  {row.get('episode_id', '')}  ({row['length']} frames)": str(
            row["episode_index"]
        )
        for row in r.rows
    }
    if len(labels) == 1:
        return next(iter(labels.values()))
    return labels[fzf_select(list(labels), prompt=prompt)[0]]


def _convert(command: "ConvertCommand") -> None:
    from pathlib import Path

    from raiden.dataset.check import format_report
    from raiden.dataset.convert import ConvertOptions, convert, find_recordings

    if command.task and [t.lower() for t in command.task] == ["all"]:
        tasks = None
    elif command.task:
        tasks = command.task
    else:
        tasks = [Path(t).name for t in select_raw_tasks(command.data_dir)]
    recordings = find_recordings(command.data_dir, tasks, command.episodes)
    opts = ConvertOptions(
        format=command.format,
        cameras=command.cameras,
        stereo=command.stereo,
        include_failures=command.include_failures,
        robot_logs=command.robot_logs,
        jobs=command.jobs,
    )
    res = convert(recordings, command.out, opts)
    print(
        f"\n{res.info['codebase_version']}: {res.info['total_episodes']} episode(s), "
        f"{res.info['total_frames']} frames -> {res.out}"
    )
    if res.failed:
        print(f"{len(res.failed)} recording(s) failed:")
        for eid, err in res.failed.items():
            print(f"  {eid}: {err}")
    if res.report is not None:
        print(format_report(res.report))
    if not res.ok:
        sys.exit(1)


def _internal_cli():
    """:mod:`raiden.internal.cli` when ``raiden/internal/`` exists (never in the public release)."""
    try:
        from raiden.internal import cli as internal
    except ModuleNotFoundError as exc:
        if exc.name != "raiden.internal":
            raise
        return None
    return internal


def _print_help() -> None:
    print("Raiden - Toolkit for policy learning with YAM bimanual robot arms")
    print()
    print("Usage: rd <command> [options]")
    print()
    print("Commands:")
    print("  teleop                      Start bimanual teleoperation")
    print("  record                      Record teleoperation demonstrations")
    print(
        "  convert                     Convert recordings to a LeRobot dataset (v3.0, --format v2.1)"
    )
    print("  upload                      Upload local raw recordings to S3")
    print("  replay                      Replay recorded follower arm motion")
    print(
        "  visualize                   Visualize an episode of a LeRobot dataset with Rerun"
    )
    print("  record_calibration_poses    Record robot poses for camera calibration")
    print(
        "  calibrate                   Run camera calibration (--method=handeye|fidex)"
    )
    print(
        "  calibrate_gello             Calibrate a passive GELLO leader and save its config"
    )
    print(
        "  align                       Align the station (arm spacing, cameras) to the reference"
    )
    print(
        "  list_devices                List all connected cameras, arms, and SpaceMouse devices"
    )
    print(
        "  list_tactile                List connected tactile devices (for tactile.json)"
    )
    print("  identify_tactile            Name each tactile board by pressing its pad")
    print("  console                     Open the interactive metadata console (TUI)")
    print("  reset_can                   Reset CAN interfaces (bring down then up)")
    print(
        "  serve                       Start the chiral policy server for live inference"
    )
    print(
        "  make_ffs_onnx               Export Fast Foundation Stereo model to ONNX / TensorRT engines"
    )
    print(
        "  make_tri_stereo_engine      Compile TRI Stereo TensorRT engine from ONNX model"
    )
    internal = _internal_cli()
    if internal is not None:
        print()
        print("Internal (raiden/internal, not in the public release):")
        for line in internal.help_lines():
            print(line)
    print()
    print("Run 'rd <command> --help' for more information on a command.")


def main():
    """Main entry point for rd command"""
    # Handle subcommands manually for better UX
    if len(sys.argv) > 1:
        subcommand = sys.argv[1]

        if subcommand == "teleop":
            sys.argv.pop(1)
            sm = _load_spacemouse_config()
            command = tyro.cli(
                TeleopCommand,
                description="Start bimanual teleoperation with improved synchronization",
                default=TeleopCommand(
                    spacemouse_path_r=sm.get("path_r", "/dev/hidraw7"),
                    spacemouse_path_l=sm.get("path_l", "/dev/hidraw6"),
                ),
            )
            run_bimanual_teleop(
                bilateral_kp=command.bilateral_kp,
                control=command.control,
                spacemouse_path_r=command.spacemouse_path_r,
                spacemouse_path_l=command.spacemouse_path_l,
                vel_scale=command.vel_scale,
                rot_scale=command.rot_scale,
                invert_rotation=command.invert_rotation,
                vr_source=command.vr_source,
                vr_scale=command.vr_scale,
                arms=command.arms,
                visualize=command.visualize,
                viz_port=command.viz_port,
                calibration_file=command.calibration_file or None,
                full_3d=command.full_3d,
                camera_config_file=CAMERA_CONFIG,
                viz_width=command.viz_width,
            )  # teleop builds its own interface internally via build_interface()

        elif subcommand == "record":
            sys.argv.pop(1)
            sm = _load_spacemouse_config()
            command = tyro.cli(
                RecordCommand,
                description="Record a demonstration with cameras and robot data",
                default=RecordCommand(
                    spacemouse_path_r=sm.get("path_r", "/dev/hidraw7"),
                    spacemouse_path_l=sm.get("path_l", "/dev/hidraw6"),
                ),
            )
            from raiden._config import S3_BASE_PREFIX, S3_BUCKET
            from raiden.s3_sync import _parse_bucket_arg

            # Fall back to RAIDEN_S3_BUCKET/RAIDEN_S3_BASE_PREFIX when --s3-bucket
            # is omitted, so stations can set the bucket once via the env var.
            s3_bucket, s3_prefix = _parse_bucket_arg(
                command.s3_bucket, command.s3_prefix, S3_BUCKET, S3_BASE_PREFIX
            )
            run_recording(
                s3_bucket=s3_bucket,
                s3_prefix=s3_prefix,
                interface=build_interface(
                    command.control,
                    spacemouse_path_r=command.spacemouse_path_r,
                    spacemouse_path_l=command.spacemouse_path_l,
                    vel_scale=command.vel_scale,
                    rot_scale=command.rot_scale,
                    invert_rotation=command.invert_rotation,
                    vr_source=command.vr_source,
                    vr_scale=command.vr_scale,
                    arms=command.arms,
                ),
                arms=command.arms,
                data_dir=command.data_dir,
                task=command.task,
                teacher=command.teacher,
                autocal=command.autocal,
                visualize=command.visualize,
                full_3d=command.full_3d,
                viz_width=command.viz_width,
                use_tactile=not command.no_tactile,
                tactile_preview=command.tactile_preview,
            )

        elif subcommand == "replay":
            sys.argv.pop(1)
            command = tyro.cli(
                ReplayCommand, description="Replay recorded follower arm motion"
            )
            if command.source == "lerobot":
                from raiden.robot.replay import run_lerobot_replay

                repo = command.repo or command.recording_dir
                if not repo:
                    print(
                        "rd replay --source lerobot --repo <dataset> [--episode <id>]"
                    )
                    sys.exit(1)
                run_lerobot_replay(
                    repo,
                    command.episode
                    if command.episode is not None
                    else _pick_episode(repo, "Replay episode> "),
                    arms=command.arms,
                    speed=command.speed,
                    stride=command.stride,
                    visualize=command.visualize,
                    full_3d=command.full_3d,
                )
                return
            if command.recording_dir is not None:
                from pathlib import Path

                recording_dir = Path(command.recording_dir)
            else:
                recording_dir = select_recording()
            run_replay(
                recording_dir,
                arms=command.arms,
                speed=command.speed,
                stride=command.stride,
                visualize=command.visualize,
                full_3d=command.full_3d,
            )

        elif subcommand == "list_devices":
            sys.argv.pop(1)
            tyro.cli(
                ListDevicesCommand,
                description="List all connected cameras, robot arms, and SpaceMouse devices",
            )
            from raiden.camera_utils import list_devices

            list_devices()

        elif subcommand == "list_tactile":
            sys.argv.pop(1)
            tyro.cli(
                ListTactileCommand,
                description="List connected tactile devices (for tactile.json)",
            )
            from raiden.tactile.base import TactileError
            from raiden.tactile.config import (
                DEFAULT_TYPE,
                load_tactile_config,
                sensor_type,
            )

            try:
                cfg = load_tactile_config()
                kind = cfg["type"] if cfg else DEFAULT_TYPE
                sys.exit(sensor_type(kind).list_devices())
            except TactileError as exc:
                sys.exit(f"rd: {exc}")

        elif subcommand == "identify_tactile":
            sys.argv.pop(1)
            command = tyro.cli(
                IdentifyTactileCommand,
                description="Name each tactile device by pressing its pad, and save the names",
            )
            from raiden.tactile.base import TactileError
            from raiden.tactile.identify import identify_tactile

            try:
                identify_tactile(
                    command.names,
                    command.config_file,
                    min_counts=command.min_counts,
                    min_taxels=command.min_taxels,
                    viewer=not command.no_viewer,
                )
            except TactileError as exc:
                sys.exit(f"rd: {exc}")

        elif subcommand == "record_calibration_poses":
            sys.argv.pop(1)
            command = tyro.cli(
                RecordCalibrationPosesCommand,
                description="Record robot poses for camera calibration",
            )
            sm = _load_spacemouse_config()
            _poses_out = command.output_file or rig_file_for_write(
                FIDEX_CALIBRATION_POSES
                if command.target == "fidex"
                else HANDEYE_CALIBRATION_POSES
            )
            # fidex wrist cal replays a single per-arm pose; handeye wants ≥5.
            _min_poses = command.min_poses or (1 if command.target == "fidex" else 5)
            print(
                f"Recording {command.target} calibration poses "
                f"(min {_min_poses}) -> {_poses_out}"
            )
            run_calibration_pose_recording(
                interface=build_interface(
                    command.control,
                    spacemouse_path_r=sm.get("path_r", command.spacemouse_path_r),
                    spacemouse_path_l=sm.get("path_l", command.spacemouse_path_l),
                    vel_scale=command.vel_scale,
                    rot_scale=command.rot_scale,
                    invert_rotation=command.invert_rotation,
                ),
                min_poses=_min_poses,
                output_file=_poses_out,
                camera_config_file=CAMERA_CONFIG,
            )

        elif subcommand == "align":
            sys.argv.pop(1)
            command = tyro.cli(
                AlignCommand,
                description="Align the station (arm spacing, scene/ego cameras) to "
                "the reference configuration",
            )
            from pathlib import Path as _Path

            from raiden.calibration.fidex import run_align

            _align_ref = command.calibration_file
            if command.pick:
                if _align_ref:
                    print("Error: --pick and --calibration-file are mutually exclusive")
                    sys.exit(1)
                from raiden.utils import fzf_select

                _raw = _Path(command.data_dir) / "raw"
                _tasks = (
                    sorted(
                        d.name
                        for d in _raw.iterdir()
                        if d.is_dir()
                        and any(
                            (ep / "calibration_results.json").exists()
                            for ep in d.iterdir()
                            if ep.is_dir()
                        )
                    )
                    if _raw.is_dir()
                    else []
                )
                if not _tasks:
                    print(f"Error: no tasks with calibration snapshots in {_raw}")
                    sys.exit(1)
                _task = fzf_select(_tasks, prompt="Align against task> ")[0]
                _eps = sorted(
                    (
                        ep.name
                        for ep in (_raw / _task).iterdir()
                        if ep.is_dir() and (ep / "calibration_results.json").exists()
                    ),
                    reverse=True,
                )
                _episode = fzf_select(_eps, prompt="Episode (newest first)> ")[0]
                _align_ref = str(_raw / _task / _episode / "calibration_results.json")
            elif not _align_ref:
                _ref = rig_file(CALIBRATION_REFERENCE)
                _align_ref = _ref if _Path(_ref).exists() else CALIBRATION_FILE
            print(f"Aligning against: {_align_ref}")
            run_align(
                camera_config_file=command.camera_config_file,
                calibration_file=_align_ref,
                vis_port=command.viz_port,
                green_mm=command.green_mm,
                green_deg=command.green_deg,
                zoom=not command.no_zoom,
                arms=command.arms,
                arms_mm=command.arms_mm,
                arms_fwd_mm=command.arms_fwd_mm,
            )

        elif subcommand == "calibrate_gello":
            sys.argv.pop(1)
            command = tyro.cli(
                CalibrateGelloCommand,
                description="Calibrate a passive GELLO leader and save its config",
            )
            import questionary  # noqa: PLC0415

            from raiden.control.gello.calibrate import (  # noqa: PLC0415
                calibrate_gello,
                pick_nickname,
            )

            nickname = command.nickname
            if nickname is None:
                # Suggest a starter-Pokémon nickname; the operator confirms or
                # re-rolls it (varied by attempt count, no RNG needed).
                attempt = 0
                while True:
                    suggestion = pick_nickname(attempt)
                    answer = questionary.text(
                        "GELLO nickname:", default=suggestion
                    ).ask()
                    if answer is None:  # Ctrl-C
                        print("Aborted.")
                        sys.exit(1)
                    answer = answer.strip()
                    if answer:
                        nickname = answer
                        break
                    attempt += 1

            print(
                "\nROM-sweep calibration: you'll capture a home reading, sweep each "
                "joint through\nits full range, then set the gripper open/close. "
                "Follow the prompts.\n"
            )
            calibrate_gello(
                port=command.port,
                nickname=nickname,
                baudrate=command.baudrate,
                start_joints=command.start_joints,
                joint_signs=command.joint_signs,
                side=command.side,
            )

        elif subcommand == "calibrate":
            sys.argv.pop(1)
            command = tyro.cli(
                CalibrateCommand,
                description="Run camera calibration (--method=handeye|fidex)",
            )

            if command.method == "handeye":
                from raiden.calibration.recorder import ChArUcoBoardConfig
                from raiden.camera_config import CameraConfig

                _cfg = CameraConfig(command.camera_config_file)
                charuco_config = ChArUcoBoardConfig(
                    squares_x=command.squares_x,
                    squares_y=command.squares_y,
                    square_length=command.square_length,
                    marker_length=command.marker_length,
                    dictionary=command.dictionary,
                )
                runner = CalibrationRunner(
                    camera_config_file=command.camera_config_file,
                    poses_file=(
                        command.poses_file or rig_file(HANDEYE_CALIBRATION_POSES)
                    ),
                    output_file=command.output_file,
                    charuco_config=charuco_config,
                )
                runner.run_calibration(
                    left_wrist_camera_id=_cfg.get_camera_by_role("left_wrist"),
                    right_wrist_camera_id=_cfg.get_camera_by_role("right_wrist"),
                    scene_camera_ids=_cfg.get_cameras_by_role("scene") or None,
                )
            else:
                # Fidex fiducial-board flow — NON-INTERACTIVE, all cameras in
                # one pass: move -> grab raw frames -> home + release motors ->
                # solve offline. No live viz, no teleop; nothing GIL-heavy runs
                # while a motor chain is live (the property the never-faulting
                # ChArUco runner has). scene/ego solved from a home burst, both
                # wrist hand-eyes from the recorded fold pose.
                from pathlib import Path as _Path

                from raiden.calibration.fidex import run_fidex_capture_replay

                _wrist_poses = command.poses_file or rig_file(FIDEX_CALIBRATION_POSES)
                # Single file: scene/ego extrinsics AND both wrist hand-eyes
                # all land in --output-file (default calibration_results.json).
                run_fidex_capture_replay(
                    scene_cam_name=command.scene_cam_name,
                    ego_cam_name="ego_camera",
                    right_wrist_cam_name="right_wrist_camera",
                    left_wrist_cam_name="left_wrist_camera",
                    camera_config_file=command.camera_config_file,
                    scene_calibration_out=command.output_file,
                    wrist_poses_file=_wrist_poses,
                    resolution=command.resolution,
                    margin=command.margin,
                    update_reference=command.update_reference,
                    update_wrists=command.update_wrists,
                    arms=command.arms,
                    dump_dir=command.dump_dir,
                )
                # Live verification: `rd teleop --visualize` (contour overlay).

        elif subcommand == "convert":
            sys.argv.pop(1)
            command = tyro.cli(
                ConvertCommand,
                description="Convert raw recordings (<data_dir>/raw/<task>/<recording>/) to a "
                "LeRobot dataset: v3.0 by default, --format v2.1 for openpi / pi0.5",
            )
            _convert(command)

        elif subcommand == "upload":
            sys.argv.pop(1)
            from pathlib import Path as _Path

            command = tyro.cli(
                UploadCommand,
                description="Upload local raw recordings to S3",
            )
            from raiden._config import S3_BASE_PREFIX, S3_BUCKET, S3_RAW_STAGE
            from raiden.s3_sync import _parse_bucket_arg, upload_local_recordings

            bucket, base = _parse_bucket_arg(
                command.bucket, command.prefix, S3_BUCKET, S3_BASE_PREFIX
            )
            if not bucket:
                print(
                    "No S3 bucket. Pass --bucket or set RAIDEN_S3_BUCKET "
                    "(e.g. s3://my-bucket/yam_datasets)."
                )
                sys.exit(1)

            from raiden.db.database import get_db as _get_db

            try:
                _db = _get_db()
            except Exception:
                _db = None

            recordings = []
            for task_dir in select_raw_tasks(
                command.data_dir, prompt="Upload task(s)> "
            ):
                tp = _Path(task_dir)
                recordings += sorted(
                    s for s in tp.iterdir() if s.is_dir() and (s / "cameras").exists()
                )
            raw_base = f"{base.rstrip('/')}/{S3_RAW_STAGE}"
            print(
                f"Uploading {len(recordings)} recording(s) → s3://{bucket}/{raw_base}"
            )
            results = upload_local_recordings(recordings, bucket, base, db=_db)
            for rec, s3_path, up, sk in results:
                print(f"  {rec.parent.name}/{rec.name}: {up} uploaded, {sk} skipped")
            print(f"\n✓ Done → s3://{bucket}/{raw_base}")

        elif subcommand == "visualize":
            sys.argv.pop(1)
            command = tyro.cli(
                VisualizeCommand,
                description="Visualize an episode of a LeRobot dataset written by rd convert",
            )
            if command.path is None:
                print("rd visualize --path <dataset> [--episode <episode_id | index>]")
                sys.exit(1)
            from raiden.dataset.viz import visualize_episode

            visualize_episode(
                command.path,
                episode=command.episode
                if command.episode is not None
                else _pick_episode(command.path, "Visualize episode> "),
                save=command.save,
                web=command.web,
                web_port=command.web_port,
                stride=command.stride,
                robot_model=command.robot_model,
                right_eye=command.right_eye,
            )

        elif subcommand == "console":
            sys.argv.pop(1)
            tyro.cli(
                ConsoleCommand,
                description=(
                    "Interactive TUI for managing Raiden demonstrations and metadata.\n\n"
                    "Tabs:\n"
                    "  Dashboard       Live counts and per-task / per-teacher breakdown\n"
                    "  Demonstrations  Full list of recorded episodes — mark success or failure,\n"
                    "                  reassign teacher / task, delete entries\n"
                    "  Teachers        Add, rename, or remove teacher records\n"
                    "  Tasks           Add, edit, or remove task definitions\n\n"
                    "Workflow:\n"
                    "  Demonstrations are marked Success or Failure directly from the\n"
                    "  teaching hardware during recording. Open the console only to\n"
                    "  correct mistakes. Only successful demonstrations are converted\n"
                    "  when you run  rd convert.\n\n"
                    "Marking during recording (without opening the console):\n"
                    "  Left pedal / leader button          Start or stop recording\n"
                    "  Middle pedal / top leader button    Mark as Success\n"
                    "  Right pedal / bottom leader button  Mark as Failure\n\n"
                    "Key bindings inside the console (? lists them all):\n"
                    "  1-4    Dashboard / Demonstrations / Teachers / Tasks\n"
                    "  y / n  Mark success / failure (Demonstrations tab)\n"
                    "  space  Select rows;  d delete;  [ / ] page\n"
                    "  S      Sync from S3;  s settings;  t light / dark;  q quit\n\n"
                    "Theme: RAIDEN_CONSOLE_THEME=light|dark (default: the terminal's\n"
                    "background when COLORFGBG says, else dark)."
                ),
            )
            from raiden.tui.app import RaidenConsole

            app = RaidenConsole()
            app.run()

        elif subcommand == "reset_can":
            sys.argv.pop(1)
            command = tyro.cli(
                ResetCanCommand,
                description="Reset CAN interfaces (bring down then up)",
            )
            from raiden.robot.controller import list_can_interfaces, reset_can_interface

            interfaces = command.interfaces or list_can_interfaces()
            if not interfaces:
                print("No CAN interfaces found.")
                sys.exit(1)
            print(
                f"Resetting {len(interfaces)} CAN interface(s) at {_CAN_BITRATE} bps..."
            )
            all_ok = True
            for iface in interfaces:
                ok = reset_can_interface(iface, bitrate=_CAN_BITRATE)
                if ok:
                    print(f"  ✓ {iface}")
                else:
                    all_ok = False
            if all_ok:
                print("Done.")
            else:
                sys.exit(1)

        elif subcommand == "serve":
            sys.argv.pop(1)
            command = tyro.cli(
                ServeCommand,
                description="Start the chiral policy server for live inference",
            )
            from raiden.server import run_server

            resize: tuple | None = None
            if command.resize_images:
                h, w = command.resize_images.split("x")
                resize = (int(h), int(w))
            run_server(
                camera_config_file=command.camera_config_file,
                calibration_file=command.calibration_file,
                host=command.host,
                port=command.port,
                stereo_method=command.stereo_method,
                ffs_scale=command.ffs_scale,
                ffs_iters=command.ffs_iters,
                tri_stereo_variant=command.tri_stereo_variant,
                max_joint_delta=command.max_joint_delta,
                action_type=command.action_type,
                no_depth=command.no_depth,
                resize_images_size=resize,
                visualize=command.visualize,
                full_3d=command.full_3d,
                control_hz=command.control_hz,
                record_dir=command.record_dir,
                record_compression=command.record_compression,
            )

        elif subcommand == "make_ffs_onnx":
            sys.argv.pop(1)
            command = tyro.cli(
                MakeFfsOnnxCommand,
                description="Export Fast Foundation Stereo model to ONNX (and optionally TensorRT engines)",
            )
            import os
            from pathlib import Path as _Path  # noqa: PLC0415

            import onnx
            import torch
            import yaml
            from omegaconf import OmegaConf

            os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")
            os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

            _ffs_dir = (
                _Path(__file__).parent.parent / "third_party" / "Fast-FoundationStereo"
            )
            sys.path.insert(0, str(_ffs_dir))
            from core.foundation_stereo import (  # noqa: PLC0415
                TrtFeatureRunner,
                TrtPostRunner,
                build_gwc_volume_triton,
            )

            save_path = _Path(command.save_path or str(WEIGHTS_DIR / "onnx"))
            save_path.mkdir(parents=True, exist_ok=True)

            assert command.height % 32 == 0 and command.width % 32 == 0, (
                f"height ({command.height}) and width ({command.width}) must both be divisible by 32"
            )

            model_dir = command.model_dir
            if model_dir is None:
                ckpts = sorted(
                    WEIGHTS_DIR.glob("*.pth"),
                    key=lambda p: p.stat().st_mtime,
                    reverse=True,
                )
                if not ckpts:
                    print(f"No *.pth checkpoint found in '{WEIGHTS_DIR}'")
                    sys.exit(1)
                model_dir = str(ckpts[0])

            print(f"Checkpoint : {model_dir}")
            print(f"Input size : {command.height} x {command.width}")
            print(f"Output dir : {save_path}")

            torch.autograd.set_grad_enabled(False)
            print("\nLoading model...")
            model = torch.load(model_dir, map_location="cpu", weights_only=False)
            model.args.max_disp = command.max_disp
            model.args.valid_iters = command.valid_iters
            model.cuda().eval()

            feature_runner = TrtFeatureRunner(model).cuda().eval()
            post_runner = TrtPostRunner(model).cuda().eval()

            left_img = (
                torch.randn(1, 3, command.height, command.width).cuda().float() * 255
            )
            right_img = (
                torch.randn(1, 3, command.height, command.width).cuda().float() * 255
            )

            feature_onnx_path = save_path / "feature_runner.onnx"
            print("\nExporting feature_runner.onnx ...")
            torch.onnx.export(
                feature_runner,
                (left_img, right_img),
                str(feature_onnx_path),
                opset_version=17,
                input_names=["left", "right"],
                output_names=[
                    "features_left_04",
                    "features_left_08",
                    "features_left_16",
                    "features_left_32",
                    "features_right_04",
                    "stem_2x",
                ],
                do_constant_folding=True,
            )
            _data_file = feature_onnx_path.with_suffix(".onnx.data")
            if _data_file.exists():
                print("  Merging external data into single file ...")
                _m = onnx.load(str(feature_onnx_path))
                onnx.save(_m, str(feature_onnx_path))
                _data_file.unlink(missing_ok=True)

            print("Exporting post_runner.onnx ...")
            (
                features_left_04,
                features_left_08,
                features_left_16,
                features_left_32,
                features_right_04,
                stem_2x,
            ) = feature_runner(left_img, right_img)
            gwc_volume = build_gwc_volume_triton(
                features_left_04.half(),
                features_right_04.half(),
                command.max_disp // 4,
                model.cv_group,
            )
            torch.onnx.export(
                post_runner,
                (
                    features_left_04,
                    features_left_08,
                    features_left_16,
                    features_left_32,
                    features_right_04,
                    stem_2x,
                    gwc_volume,
                ),
                str(save_path / "post_runner.onnx"),
                opset_version=17,
                input_names=[
                    "features_left_04",
                    "features_left_08",
                    "features_left_16",
                    "features_left_32",
                    "features_right_04",
                    "stem_2x",
                    "gwc_volume",
                ],
                output_names=["disp"],
                do_constant_folding=True,
                dynamo=False,
            )

            cfg = OmegaConf.to_container(model.args)
            cfg["image_h"] = command.height
            cfg["image_w"] = command.width
            cfg["cv_group"] = model.cv_group
            with open(save_path / "onnx.yaml", "w") as f:
                yaml.safe_dump(cfg, f)

            print(f"\nDone. Files written to {save_path}/")

            if command.build_engines:
                import tensorrt as trt  # noqa: PLC0415

                trt_logger = trt.Logger(trt.Logger.WARNING)
                trt.init_libnvinfer_plugins(trt_logger, "")
                for name in ("feature_runner", "post_runner"):
                    onnx_path = save_path / f"{name}.onnx"
                    engine_path = save_path / f"{name}.engine"
                    print(f"\nBuilding {name}.engine (may take several minutes)...")
                    builder = trt.Builder(trt_logger)
                    network = builder.create_network()
                    parser = trt.OnnxParser(network, trt_logger)
                    with open(onnx_path, "rb") as f:
                        ok = parser.parse(f.read())
                    if not ok:
                        for i in range(parser.num_errors):
                            print(f"  Parse error: {parser.get_error(i)}")
                        print(f"Failed to parse {onnx_path}")
                        sys.exit(1)
                    config = builder.create_builder_config()
                    config.set_flag(trt.BuilderFlag.FP16)
                    engine_mem = builder.build_serialized_network(network, config)
                    if engine_mem is None:
                        print(f"TensorRT failed to build engine for {name}")
                        sys.exit(1)
                    engine_bytes = bytes(engine_mem)
                    print(f"  Engine size: {len(engine_bytes) / 1024 / 1024:.1f} MiB")
                    with open(engine_path, "wb") as f:
                        f.write(engine_bytes)
                    print(f"  Saved {engine_path}")
                print(
                    "\nTensorRT engines ready. rd convert will use them automatically."
                )

        elif subcommand == "make_tri_stereo_engine":
            sys.argv.pop(1)
            command = tyro.cli(
                MakeTriStereoEngineCommand,
                description="Compile TRI Stereo TensorRT engine from ONNX model",
            )
            import tensorrt as trt  # noqa: PLC0415
            from pathlib import Path as _Path  # noqa: PLC0415

            _tri_stereo_weights = (
                _Path(__file__).parent.parent / "weights" / "tri_stereo"
            )
            onnx_path = (
                _Path(command.onnx)
                if command.onnx
                else _tri_stereo_weights / f"stereo_{command.variant}.onnx"
            )
            engine_path = (
                _Path(command.engine)
                if command.engine
                else _tri_stereo_weights / f"stereo_{command.variant}.engine"
            )

            if not onnx_path.exists():
                print(f"ONNX model not found: {onnx_path}")
                print("Run: git lfs pull")
                sys.exit(1)

            print(f"ONNX    : {onnx_path}")
            print(f"Engine  : {engine_path}")
            print(f"FP16    : {command.fp16}")
            print("\nBuilding TensorRT engine (may take several minutes)...")

            trt_logger = trt.Logger(trt.Logger.ERROR)
            trt_builder = trt.Builder(trt_logger)
            trt_network = trt_builder.create_network(
                1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
            )
            trt_parser = trt.OnnxParser(trt_network, trt_logger)
            if not trt_parser.parse_from_file(str(onnx_path)):
                print(f"Failed to parse ONNX model: {onnx_path}")
                sys.exit(1)
            trt_config = trt_builder.create_builder_config()
            if command.fp16:
                trt_config.set_flag(trt.BuilderFlag.FP16)
            serialized = trt_builder.build_serialized_network(trt_network, trt_config)
            if serialized is None:
                print("TensorRT engine build failed.")
                sys.exit(1)
            engine_path.parent.mkdir(parents=True, exist_ok=True)
            with open(engine_path, "wb") as f:
                f.write(serialized)
            print(f"\nSaved engine to {engine_path}")

        else:
            internal = _internal_cli()
            if internal is not None and subcommand in internal.COMMANDS:
                sys.argv.pop(1)
                internal.run(subcommand)
                return
            _print_help()
            # Asking for help is not a usage error; an unknown command is.
            sys.exit(0 if subcommand in ("-h", "--help", "help") else 1)
    else:
        _print_help()
        sys.exit(0)


if __name__ == "__main__":
    main()
