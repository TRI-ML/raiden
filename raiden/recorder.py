"""Demonstration recorder – cameras at 30 fps, robot joints at ~100 Hz.

Thread layout during a recording session::

    teleop-right     : follower_r mirrors leader_r at 100 Hz  (background, per episode)
    teleop-left      : follower_l mirrors leader_l at 100 Hz  (background, per episode)
    camera-<name>    : camera.grab() loop per camera          (active while recording)
    robot-recorder   : reads all joint observations at 100 Hz (active while recording)

Cameras are opened once at session start and stay open across episodes.
Teleop threads are started/stopped per episode.
Camera and robot threads are started/stopped per recording episode.

Output layout::

    data/raw/<task_name>/<episode_idx>/
        metadata.json
        robot_data.npz
        cameras/
            scene_camera.svo2
            left_wrist_camera.svo2
            right_wrist_camera.svo2
            ...
        tactile/                    # only with ~/.config/raiden/tactile.json
            <sensor>/tactile.npz, manifest.json, take.json   (OpenTac take format)

After conversion (``rd convert``) each camera directory is expanded into
PNG frames and depth maps.
"""

import json
import re
import select
import shutil
import signal
import sys
import termios
import threading
import time
import tty
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from raiden._config import (
    CALIBRATION_FILE,
    CAMERA_CONFIG,
    TACTILE_CONFIG,
    station_name,
)
from raiden._config import gripper as configured_gripper
from raiden.camera_config import CameraConfig
from raiden.cameras import Camera
from raiden.control import TeleopInterface
from raiden.db.database import get_db
from raiden.hardware import active as active_hardware
from raiden.robot.controller import RobotController
from raiden.tactile.base import TactileError, TactileSensors, measure_clock_offset_ns
from raiden.tactile.config import load_tactile_config
from raiden.utils import fzf_select

# ---------------------------------------------------------------------------
# Metadata
# ---------------------------------------------------------------------------


@dataclass
class RecordingMetadata:
    task_name: str
    task_instruction: str
    timestamp: str
    duration_s: float
    robot_frames: int
    robot_hz: float
    cameras: List[str]
    camera_fps: int
    control: str = "leader"
    complete: bool = False
    converted: bool = False
    # Curation fields that previously lived only in the local DB.  Logged here so
    # a recording on S3 is self-describing (recoverable by discovery on any node).
    teacher_name: Optional[str] = None
    status: str = "pending"
    camera_config: Optional[dict] = None
    # Collection station; with timestamp it gives each recording a globally
    # unique S3 folder (local dirs are per-machine counters that would collide).
    station_name: Optional[str] = None
    # Where the arms and cameras came from: {"backend": "station"} on a physical
    # station; a simulator also records its versions, task and asset hashes.
    hardware: Optional[dict] = None
    # The gripper the arms carried (raiden._config.gripper(): "finray" or
    # "linear_4310"); None in recordings from before it was recorded.
    gripper: Optional[str] = None


# ---------------------------------------------------------------------------
# DemonstrationRecorder
# ---------------------------------------------------------------------------


class DemonstrationRecorder:
    """Manages one recording episode.

    Cameras are opened before this object is created and remain open across
    episodes (opening/closing ZED cameras is slow).  start_recording() /
    stop_recording() toggle the SVO2 writers and the robot data thread.

    stop_recording() does NOT close cameras or shut down robots — the caller
    (run_recording) is responsible for that at session end.
    """

    def __init__(
        self,
        cameras: List[Camera],
        robot_controller: RobotController,
        recording_dir: Path,
        task_name: str,
        task_instruction: str,
        interface: TeleopInterface,
        teacher_name: Optional[str] = None,
        camera_config: Optional[dict] = None,
        viz=None,
        compression: Optional[str] = None,
        tactile: Optional[TactileSensors] = None,
        tactile_viewer=None,
    ):
        self.cameras = cameras
        self.robot_controller = robot_controller
        self.recording_dir = recording_dir
        self.task_name = task_name
        self.task_instruction = task_instruction
        self.interface = interface
        self.teacher_name = teacher_name
        self.camera_config = camera_config
        # SVO2 codec forwarded to ZED cameras: None/"h264" default, "h265",
        # or "lossless" (PNG/ZSTD — every pixel preserved, for training).
        self.compression = compression
        # Optional LiveVisualizer. The recorder owns the camera grab loops
        # during an episode, so IT feeds the viewer (a second grabber would
        # race the SVO capture) — every 3rd frame, and joints at ~10 Hz from
        # the robot loop.
        self._viz = viz
        # Tactile sensors (opened once per session by run_recording), or None.
        self.tactile = tactile
        self._tactile_meta: Optional[Dict] = None  # -> metadata.json["tactile"]
        self._tactile_started = False
        # Live tactile window (rd record --tactile-preview), or None.
        self._tactile_viewer = tactile_viewer

        self.cameras_dir = recording_dir / "cameras"

        self.is_recording = False
        self._stop_event = threading.Event()
        self._threads: List[threading.Thread] = []

        # Robot data accumulated during one episode
        self._robot_frames: List[Dict] = []
        self._start_time: float = 0.0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def start_tactile(self) -> None:
        """Zero every tactile sensor and start its take for this episode.

        Call it the moment the operator presses start, before teleop and the
        cameras start, so the zero (mean of each sensor's last frames) is taken
        with the grippers still at rest. Frames are stamped on the host clock;
        the offset to the reference camera's clock is measured here and again
        at stop. Runs once per episode; start_recording() calls it if needed.
        """
        if self.tactile is None or self._tactile_started:
            return
        self._tactile_started = True
        self.recording_dir.mkdir(parents=True, exist_ok=True)
        try:
            offset = measure_clock_offset_ns(self.cameras[0].get_current_timestamp_ns)
            reply = self.tactile.start_episode(self.recording_dir)
            self._tactile_meta = {
                "type": self.tactile.kind,
                "sensors": self.tactile.sensors,
                "clock_offset_ns_start": offset,
                "t_start_host": reply.get("t_start"),
                # Reset at this episode's start; the arrays are in each take.
                "baseline": reply.get("baseline"),
            }
            if reply.get("warning"):
                self._tactile_meta["warning_start"] = reply["warning"]
            self._viewer_call(
                "episode_started", self.recording_dir.name, reply.get("baselines")
            )
        except TactileError as e:
            print(f"\n  WARNING: tactile not recording this episode: {e}\n")
            self._tactile_meta = {"error": str(e)}

    def _viewer_call(self, method: str, *args) -> None:
        """Tell the live tactile window; it must never disturb the recording."""
        if self._tactile_viewer is None:
            return
        try:
            getattr(self._tactile_viewer, method)(*args)
        except Exception:
            pass

    def _stop_tactile(self) -> None:
        """Save the tactile takes and measure the clock offset again."""
        self._viewer_call("episode_stopped")
        meta = self._tactile_meta
        if self.tactile is None or not meta or "error" in meta:
            return
        try:
            meta["clock_offset_ns_stop"] = measure_clock_offset_ns(
                self.cameras[0].get_current_timestamp_ns
            )
        except Exception as e:
            print(f"  Warning: tactile clock offset at stop: {e}")
        try:
            reply = self.tactile.stop_episode()
            meta["t_stop_host"] = reply.get("t_stop")
            meta["takes"] = reply.get("sensors", {})
            if reply.get("warning"):
                meta["warning_stop"] = reply["warning"]
            if not reply.get("ok"):
                meta["error"] = reply.get("error")
        except TactileError as e:
            print(f"  WARNING: tactile data may be missing: {e}")
            meta["error"] = str(e)

    def start_recording(self) -> None:
        if self.is_recording:
            return

        self.recording_dir.mkdir(parents=True, exist_ok=True)
        self.cameras_dir.mkdir(parents=True, exist_ok=True)

        self.is_recording = True
        self._start_time = time.monotonic()
        self._robot_frames = []
        self._stop_event.clear()
        self._threads = []
        self._camera_start_times_ns: Dict[str, int] = {}

        # Start all cameras in parallel so they begin recording simultaneously.
        # Sequential starts would introduce a per-camera startup offset (e.g.
        # ~50 frames for RealSense due to pipeline restart) that misaligns ZED
        # and bag frames.
        def _start_one(camera) -> None:
            path = self.cameras_dir / f"{camera.name}.{camera.recording_extension}"
            t0 = time.time_ns()
            camera.start_recording(path, compression=self.compression)
            self._camera_start_times_ns[camera.name] = t0

        start_threads = [
            threading.Thread(target=_start_one, args=(cam,), daemon=True)
            for cam in self.cameras
        ]
        for t in start_threads:
            t.start()
        for t in start_threads:
            t.join()

        # Normally already done by run_recording right at the start press.
        self.start_tactile()

        # One camera grab thread per camera (naturally rate-limited by SDK)
        for camera in self.cameras:
            t = threading.Thread(
                target=self._camera_loop,
                args=(camera, self._stop_event),
                name=f"camera-{camera.name}",
                daemon=True,
            )
            t.start()
            self._threads.append(t)

        # Robot data recording thread — uses the first camera as a shared clock
        # reference so that robot timestamps are on the same clock as camera
        # frame timestamps (enabling direct interpolation at conversion time).
        t = threading.Thread(
            target=self._robot_loop,
            args=(self._stop_event, self.cameras[0]),
            name="robot-recorder",
            daemon=True,
        )
        t.start()
        self._threads.append(t)

        print("\n" + "!" * 60)
        print("  RECORDING STARTED")
        print("!" * 60)
        print("  Press the button again to stop recording\n")

    def stop_recording(self, complete: bool = True, status: str = "pending") -> Path:
        """Stop the current recording episode and persist data.

        Shuts down the robot controller (returns home + closes motor connections)
        and stops camera recording, but does NOT close cameras — they stay open
        so the next episode can start without re-initialising the camera SDK.
        The caller is responsible for calling camera.close() at session end.

        Args:
            complete: Set to True when the episode was cleanly stopped by the
                      user.  Set to False on crash / Ctrl-C so the directory
                      can be detected as incomplete and overridden next run.
            status: The success/failure verdict ("success"/"failure"/"pending")
                    to record in metadata.json, kept in sync with the DB so the
                    DB is recoverable from S3.
        """
        if not self.is_recording:
            return self.recording_dir

        self.is_recording = False
        self._stop_event.set()
        duration = time.monotonic() - self._start_time

        # Tactile first: right when the operator stops, before the arms return
        # home, and while the reference camera can still be read.
        self._stop_tactile()

        # Shut down robot (return home + close motor connections).
        # Motors must be closed between episodes — keeping them alive idle
        # causes DM4310 CAN watchdog errors due to lack of regular commands.
        self.robot_controller.shutdown()

        # Wait for threads (camera grab threads will exit within one frame period)
        for t in self._threads:
            t.join(timeout=3.0)

        # Finalise SVO2 / bag files but keep cameras open — run in parallel so
        # all cameras stop at the same time (avoids trailing frames on one camera).
        stop_threads = [
            threading.Thread(target=camera.stop_recording, daemon=True)
            for camera in self.cameras
        ]
        for t in stop_threads:
            t.start()
        for t in stop_threads:
            t.join()

        print("\n" + "!" * 60)
        print("  RECORDING STOPPED")
        print(f"  Duration : {duration:.2f} s")
        print(f"  Robot frames : {len(self._robot_frames)}")
        print("!" * 60 + "\n")

        # Persist robot data
        self._save_robot_data()
        self._save_metadata(duration, complete=complete, status=status)

        return self.recording_dir

    # ------------------------------------------------------------------
    # Background threads
    # ------------------------------------------------------------------

    def _camera_loop(self, camera: Camera, stop_event: threading.Event) -> None:
        """Grab loop – camera SDK rate-limits to its own FPS (30 Hz)."""
        import cv2

        count = 0
        while not stop_event.is_set():
            if not camera.grab():
                continue
            count += 1
            # Live view: every 3rd frame (~10 FPS), resized like teleop's
            # stream loop (source aspect ratio).
            if self._viz is not None and count % 3 == 0:
                try:
                    frame = camera.get_frame()
                    h, w = frame.color.shape[:2]
                    sw = self._viz.stream_width
                    small = cv2.resize(
                        frame.color,
                        (sw, int(round(sw * h / w))),
                        interpolation=cv2.INTER_AREA,
                    )
                    self._viz.update_camera(camera.name, small[:, :, ::-1])
                except Exception:
                    pass  # viz is best-effort; never disturb the recording

    def _robot_loop(self, stop_event: threading.Event, ref_camera) -> None:
        """Read joint observations at ~100 Hz and buffer them.

        Timestamps are recorded via ``ref_camera.get_current_timestamp_ns()``.

        - ZED cameras override this to return the ZED SDK hardware clock, which
          is on the same clock as the frame timestamps in the SVO2 file.
          Direct interpolation at conversion time requires no correction.
        - RealSense cameras fall back to ``time.time_ns()`` (system wall clock),
          while frame timestamps use the RealSense hardware clock.  The offset
          between the two clocks is measured once per session and stored in
          ``metadata.json`` as ``realsense_clock_offsets``, then applied at
          conversion time.
        """
        target_dt = 0.01  # 100 Hz
        n = 0
        while not stop_event.is_set():
            loop_start = time.monotonic()

            try:
                ts_ns = ref_camera.get_current_timestamp_ns()
                obs = self.robot_controller.get_all_observations()
                cmd = self.robot_controller.get_last_commanded_positions()
                self._robot_frames.append({"t": ts_ns, "obs": obs, "cmd": cmd})
                n += 1
                if self._viz is not None and n % 10 == 0:  # viz at ~10 Hz
                    # i2rt observations split the gripper out of joint_pos
                    # (6 arm joints + separate gripper_pos); the visualizer
                    # wants the 7-DoF vector teleop feeds it.
                    def _q7(o):
                        if o is None or "joint_pos" not in o:
                            return None
                        q = np.asarray(o["joint_pos"], dtype=np.float64)
                        g = o.get("gripper_pos")
                        return q if g is None else np.append(q, g)

                    self._viz.update_joints(
                        left_joint_pos=_q7(obs.get("follower_l")),
                        right_joint_pos=_q7(obs.get("follower_r")),
                    )
            except Exception as e:
                print(f"  Warning: robot observation failed: {e}")

            elapsed = time.monotonic() - loop_start
            sleep_time = target_dt - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

    # ------------------------------------------------------------------
    # Persistence helpers
    # ------------------------------------------------------------------

    def _save_robot_data(self) -> None:
        """Flatten the robot frame list into per-key numpy arrays and save .npz."""
        output_file = self.recording_dir / "robot_data.npz"
        n = len(self._robot_frames)

        if n == 0:
            print("  Warning: no robot frames recorded")
            return

        data: Dict[str, np.ndarray] = {}
        data["timestamps"] = np.array(
            [f["t"] for f in self._robot_frames], dtype=np.int64
        )

        # Collect all robot names present in the first frame
        robot_names = list(self._robot_frames[0]["obs"].keys())

        for robot_name in robot_names:
            obs_keys = list(self._robot_frames[0]["obs"][robot_name].keys())
            for key in obs_keys:
                arr = np.stack([f["obs"][robot_name][key] for f in self._robot_frames])
                data[f"{robot_name}_{key}"] = arr

        # Build combined 7-DOF arrays for follower arms.
        # follower_<arm>_joint_pos_7d  — executed: arm joints (6) + gripper (1)
        # follower_<arm>_joint_cmd     — commanded: 7-DOF sent to command_joint_pos
        for arm_key in ("follower_r", "follower_l"):
            jp_key = f"{arm_key}_joint_pos"
            gp_key = f"{arm_key}_gripper_pos"
            if jp_key in data and gp_key in data:
                grip = data[gp_key].reshape(n, 1).astype(np.float32)
                data[f"{arm_key}_joint_pos_7d"] = np.concatenate(
                    [data[jp_key].astype(np.float32), grip], axis=1
                )

            # Build cmd array, falling back to actual joint pos for frames
            # where no command has been issued yet (e.g. the first few frames
            # before the first teleop command is processed).
            pos7d_key = f"{arm_key}_joint_pos_7d"
            raw_cmds = [f["cmd"].get(arm_key) for f in self._robot_frames]
            if jp_key in data:
                # This arm was active — cmd data is required.
                if not any(c is not None for c in raw_cmds):
                    raise RuntimeError(
                        f"No commanded positions recorded for {arm_key}. "
                        "The teleop loop never issued a command to this arm."
                    )
                fallback = None
                filled: list = []
                for i, c in enumerate(raw_cmds):
                    if c is not None:
                        fallback = c
                    if fallback is not None:
                        filled.append(fallback)
                    elif pos7d_key in data:
                        filled.append(data[pos7d_key][i])
                if len(filled) != n:
                    raise RuntimeError(
                        f"Could not build complete cmd array for {arm_key}: "
                        f"got {len(filled)}/{n} frames."
                    )
                data[f"{arm_key}_joint_cmd"] = np.stack(filled).astype(np.float32)

        np.savez_compressed(output_file, **data)
        print(f"  ✓ Robot data saved  ({n} frames) → {output_file}")

    def _save_metadata(
        self, duration: float, complete: bool = True, status: str = "pending"
    ) -> None:
        output_file = self.recording_dir / "metadata.json"
        n = len(self._robot_frames)
        hz = n / duration if duration > 0 else 0.0

        meta = RecordingMetadata(
            task_name=self.task_name,
            task_instruction=self.task_instruction,
            timestamp=datetime.now().isoformat(),
            duration_s=round(duration, 3),
            robot_frames=n,
            robot_hz=round(hz, 1),
            cameras=[c.name for c in self.cameras],
            camera_fps=30,
            control=self.interface.name,
            complete=complete,
            converted=False,
            teacher_name=self.teacher_name,
            # The success/failure verdict, not derived from `complete`: a clean
            # recording can still be marked a failure.  Mirrors the DB `status`
            # so the DB is recoverable from metadata.json on S3.
            status=status,
            camera_config=self.camera_config,
            station_name=station_name(),
            hardware=dict(active_hardware().provenance()),
            gripper=configured_gripper(),
        )

        meta_dict = asdict(meta)

        if self._camera_start_times_ns:
            meta_dict["camera_start_times_ns"] = self._camera_start_times_ns

        rs_offsets = {
            cam.name: cam._clock_offset_ns
            for cam in self.cameras
            if getattr(cam, "_clock_offset_ns", None) is not None
        }
        if rs_offsets:
            meta_dict["realsense_clock_offsets"] = rs_offsets

        if self._tactile_meta is not None:
            meta_dict["tactile"] = self._tactile_meta

        with open(output_file, "w") as f:
            json.dump(meta_dict, f, indent=2)

        print(f"  ✓ Metadata saved → {output_file}")


# ---------------------------------------------------------------------------
# DaggerRecorder — HG-DAgger rollout recording on shared, live camera handles
# ---------------------------------------------------------------------------

# Joints per follower arm (6 revolute + 1 gripper) in the 14-D command vector.
_DAGGER_DOF = 7


class DaggerRecorder:
    """Record an HG-DAgger rollout in the exact ``rd record`` on-disk layout.

    Unlike :class:`DemonstrationRecorder`, this does NOT own cameras, a grab
    loop, or CAN — the running internal inference loop
    owns all of that.  It simply:

    1. Toggles SVO2 recording on the inference loop's *already-open* live ZED
       handles (``server._cam_handles`` — raw ``sl.Camera`` objects, NOT the
       :class:`raiden.cameras.Camera` wrappers ``DemonstrationRecorder`` uses).
       Every existing inference ``grab()`` then also writes an SVO2 frame, so no
       second ZED process is spawned.  The loop must quiesce its grab threads
       (``server._grab_paused``) around ``start()``/``stop()`` to avoid the ZED
       ``grab()`` vs ``(en|dis)able_recording`` deadlock.
    2. Buffers per-step observations + the commanded 14-D joints + a
       ``control_source`` flag (0 = policy, 1 = human takeover), then writes
       ``robot_data.npz`` + ``metadata.json`` so ``rd convert`` ingests it
       unchanged (``control_source`` becomes a per-frame label).

    Output layout (identical to ``rd record``)::

        <recording_dir>/
            cameras/<name>.svo2
            robot_data.npz        # standard keys + control_source (N,) int8
            metadata.json         # episode_kind='dagger', intervention_ratio

    ``robot_data.npz`` includes ``follower_{l,r}_joint_cmd`` (built from the
    loop's commanded actions) because the TRI converter *requires* commanded
    poses to build action labels — unlike the YAM converter it will not fall
    back to observed positions.
    """

    def __init__(
        self,
        cam_handles: Dict[str, dict],
        robot_controller: RobotController,
        recording_dir: Path,
        task_name: str,
        task_instruction: str,
        camera_fps: int = 30,
    ):
        self.cam_handles = cam_handles
        self.robot_controller = robot_controller
        self.recording_dir = recording_dir
        self.task_name = task_name
        self.task_instruction = task_instruction
        self.camera_fps = camera_fps

        self.cameras_dir = recording_dir / "cameras"
        self.cameras_dir.mkdir(parents=True, exist_ok=True)

        self.is_recording = False
        self._frames: List[Dict] = []
        self._start_time: float = 0.0

    def start(self) -> None:
        """Enable SVO2 recording on each live ZED handle and begin buffering."""
        if self.is_recording:
            return
        import pyzed.sl as sl

        # DaggerRecorder can only record ZED handles (raw sl.Camera + SVO2). Warn
        # loudly if any configured camera is skipped so the resulting dagger
        # episode's smaller camera set is not a silent divergence from teleop
        # recordings (a data-quality trap this toolkit exists to prevent).
        skipped = [n for n, h in self.cam_handles.items() if h.get("type") != "zed"]
        if skipped:
            print(
                f"  Warning: DaggerRecorder records ZED cameras only — NOT "
                f"recording {skipped}. Dagger episodes will have fewer cameras "
                f"than `rd record` teleop episodes for this task."
            )

        for name, handle in self.cam_handles.items():
            # Only ZED handles carry a raw sl.Camera we can record from; a
            # RealSense handle has a 'pipeline' but no 'camera' and is skipped.
            if handle.get("type") != "zed":
                continue
            cam = handle.get("camera")
            if cam is None:
                continue
            params = sl.RecordingParameters()
            # Match raiden.cameras.zed.ZedCamera.start_recording so the SVO2
            # files are identical to those produced by `rd record`.
            params.compression_mode = sl.SVO_COMPRESSION_MODE.H264
            params.video_filename = str(self.cameras_dir / f"{name}.svo2")
            status = cam.enable_recording(params)
            if status != sl.ERROR_CODE.SUCCESS:
                print(f"  Warning: SVO2 recording failed for '{name}': {status}")

        self._frames = []
        self._start_time = time.monotonic()
        self.is_recording = True

    def add_frame(
        self, t_ns: int, obs: Dict, control_source: int, joint_cmd: np.ndarray
    ) -> None:
        """Buffer one rollout frame (call once per inference control step).

        Args:
            t_ns: camera-SDK-clock timestamp (aligns with SVO2 frame timestamps).
            obs: ``robot_controller.get_all_observations()`` snapshot.
            control_source: 0 = policy drove this frame, 1 = human takeover.
            joint_cmd: (14,) commanded joints ``[left(7), right(7)]`` (TRI order).
        """
        if not self.is_recording:
            return
        self._frames.append(
            {
                "t": int(t_ns),
                "obs": obs,
                "control_source": int(control_source),
                "cmd": np.asarray(joint_cmd, dtype=np.float32),
            }
        )

    def stop(self, complete: bool = True, verdict: Optional[str] = None) -> Path:
        """Disable SVO2 recording and persist robot_data.npz + metadata.json."""
        if not self.is_recording:
            return self.recording_dir
        self.is_recording = False
        # Duration from the buffered frame timestamps (camera SDK clock), NOT
        # wall clock: stop() runs AFTER the shutdown home move, so
        # monotonic() - _start_time would over-count by the home-move seconds
        # and understate robot_hz.  The frame span is the true data duration.
        if len(self._frames) >= 2:
            duration = (self._frames[-1]["t"] - self._frames[0]["t"]) / 1e9
        else:
            duration = time.monotonic() - self._start_time

        for handle in self.cam_handles.values():
            if handle.get("type") != "zed":
                continue
            cam = handle.get("camera")
            if cam is not None:
                try:
                    cam.disable_recording()
                except Exception:
                    pass

        self._save_robot_data()
        self._save_metadata(duration, complete=complete, verdict=verdict)
        return self.recording_dir

    def discard(self) -> None:
        """Disable SVO2 recording and delete the episode directory (no save)."""
        self.is_recording = False
        for handle in self.cam_handles.values():
            if handle.get("type") != "zed":
                continue
            cam = handle.get("camera")
            if cam is not None:
                try:
                    cam.disable_recording()
                except Exception:
                    pass
        try:
            shutil.rmtree(self.recording_dir)
        except Exception as exc:
            print(f"  (discard cleanup error: {exc})")

    # ------------------------------------------------------------------

    def _save_robot_data(self) -> None:
        """Stack buffered frames into robot_data.npz (same keys as rd record)."""
        output_file = self.recording_dir / "robot_data.npz"
        n = len(self._frames)
        if n == 0:
            print("  Warning: no rollout frames recorded")
            return

        data: Dict[str, np.ndarray] = {}
        data["timestamps"] = np.array([f["t"] for f in self._frames], dtype=np.int64)

        # Stack every observation key for every robot (mirrors
        # DemonstrationRecorder._save_robot_data).
        robot_names = list(self._frames[0]["obs"].keys())
        for robot_name in robot_names:
            obs_keys = list(self._frames[0]["obs"][robot_name].keys())
            for key in obs_keys:
                arr = np.stack([f["obs"][robot_name][key] for f in self._frames])
                data[f"{robot_name}_{key}"] = arr

        # follower_<arm>_joint_pos_7d — observed: arm joints (6) + gripper (1).
        for arm_key in ("follower_r", "follower_l"):
            jp_key = f"{arm_key}_joint_pos"
            gp_key = f"{arm_key}_gripper_pos"
            if jp_key in data and gp_key in data:
                grip = data[gp_key].reshape(n, 1).astype(np.float32)
                data[f"{arm_key}_joint_pos_7d"] = np.concatenate(
                    [data[jp_key].astype(np.float32), grip], axis=1
                )

        # follower_<arm>_joint_cmd — commanded: the 14-D action this loop sent
        # ([left(7), right(7)], TRI order).  Required by the TRI converter.
        cmds = np.stack([f["cmd"] for f in self._frames]).astype(np.float32)  # (N,14)
        if "follower_l_joint_pos" in data:
            data["follower_l_joint_cmd"] = cmds[:, :_DAGGER_DOF]
        if "follower_r_joint_pos" in data:
            data["follower_r_joint_cmd"] = cmds[:, _DAGGER_DOF : _DAGGER_DOF * 2]

        # Per-frame HG-DAgger control_source flag (0 = policy, 1 = human).
        data["control_source"] = np.array(
            [f["control_source"] for f in self._frames], dtype=np.int8
        )

        np.savez_compressed(output_file, **data)
        print(f"  ✓ Rollout data saved  ({n} frames) → {output_file}")

    def _save_metadata(
        self, duration: float, complete: bool = True, verdict: Optional[str] = None
    ) -> None:
        output_file = self.recording_dir / "metadata.json"
        n = len(self._frames)
        hz = n / duration if duration > 0 else 0.0
        ratio = (
            float(np.mean([f["control_source"] for f in self._frames])) if n else 0.0
        )

        # Only ZED handles actually wrote an SVO2 file; list just those so
        # `rd convert` doesn't look for a video that was never recorded.
        recorded_cameras = [
            name
            for name, handle in self.cam_handles.items()
            if handle.get("type") == "zed" and handle.get("camera") is not None
        ]
        meta = RecordingMetadata(
            task_name=self.task_name,
            task_instruction=self.task_instruction,
            timestamp=datetime.now().isoformat(),
            duration_s=round(duration, 3),
            robot_frames=n,
            robot_hz=round(hz, 1),
            cameras=recorded_cameras,
            camera_fps=self.camera_fps,
            control="dagger",
            complete=complete,
            converted=False,
            # Same provenance fields DemonstrationRecorder writes, so a DAgger
            # episode converts with the right gripper model.
            hardware=dict(active_hardware().provenance()),
            gripper=configured_gripper(),
        )
        # Extra keys beyond the RecordingMetadata dataclass (same pattern as
        # DemonstrationRecorder's camera_start_times_ns).  Keeping them out of
        # the dataclass leaves DemonstrationRecorder's metadata.json unchanged.
        # rd convert carries episode_kind + intervention_ratio into the dataset,
        # to weight the human corrections.
        meta_dict = asdict(meta)
        meta_dict["verdict"] = verdict
        meta_dict["episode_kind"] = "dagger"
        meta_dict["intervention_ratio"] = round(ratio, 4)

        with open(output_file, "w") as f:
            json.dump(meta_dict, f, indent=2)
        print(f"  ✓ Metadata saved → {output_file}  (intervention_ratio={ratio:.2f})")


# ---------------------------------------------------------------------------
# Camera factory
# ---------------------------------------------------------------------------


def load_cameras_from_config(
    config_file: str = CAMERA_CONFIG,
    enable_depth: bool = False,
) -> List[Camera]:
    """Create Camera instances for every entry in camera.json."""
    cfg = CameraConfig(config_file)
    names = cfg.list_camera_names()

    results: dict = {}
    errors: dict = {}

    def _open(name: str) -> None:
        try:
            cam = cfg.create_camera(name)
            cam.open(enable_depth=enable_depth)
            cam_type = cfg.get_camera_type(name)
            serial = cfg.get_serial_by_name(name)
            print(f"  ✓ Camera '{name}' opened ({cam_type}, serial: {serial})")
            results[name] = cam
        except Exception as exc:
            errors[name] = exc

    threads = [
        threading.Thread(target=_open, args=(name,), daemon=True) for name in names
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    if errors:
        raise RuntimeError(f"Camera initialization failed: {errors}")

    # Return cameras in config order.
    return [results[name] for name in names]


# ---------------------------------------------------------------------------
# Task selection
# ---------------------------------------------------------------------------


_TASK_NAME_RE = re.compile(r"^[A-Za-z0-9_]+$")


def validate_task_name(name: str) -> str | None:
    """Return an error message if *name* is invalid, otherwise None.

    Valid names contain only letters, digits, and underscores — no spaces.
    Examples: ``PickUpApple``, ``pick_up_apple``, ``task01``.
    """
    if not name:
        return "Task name cannot be empty."
    if not _TASK_NAME_RE.match(name):
        return "Task name must contain only letters, digits, and underscores (no spaces). E.g. PickUpApple or pick_up_apple."
    return None


def select_task(name: str = "") -> tuple[str, str]:
    """The task ``name`` from the database, or one chosen (or created) with fzf."""
    db = get_db()
    if name:
        task = db.get_task_by_name(name)
        if task is None:
            known = ", ".join(t["name"] for t in db.get_tasks()) or "none"
            print(f"Error: no task {name!r} in the recording database (known: {known})")
            sys.exit(1)
        return task["name"], task["instruction"]
    tasks = db.get_tasks()

    _NEW = "<< Add new task >>"
    labels = {f"{t['name']}  ({t['instruction']})": t for t in reversed(tasks)}
    chosen = fzf_select([_NEW] + list(labels), prompt="Record task> ")[0]

    if chosen == _NEW:
        name = input("  New task name: ").strip()
        err = validate_task_name(name)
        if err:
            print(f"Error: {err}")
            sys.exit(1)
        instruction = input("  Task instruction: ").strip()
        if not instruction:
            print("Error: task instruction cannot be empty")
            sys.exit(1)
        task = db.get_task_by_name(name)
        if task is None:
            db.add_task(name, instruction)
            task = db.get_task_by_name(name)
        return task["name"], task["instruction"]

    task = labels[chosen]
    return task["name"], task["instruction"]


def select_teacher(name: str = "") -> int:
    """The DB id of teacher ``name`` (added if new), or of one chosen with fzf."""
    db = get_db()
    if name:
        existing = db.get_teacher_by_name(name)
        return existing["id"] if existing else db.add_teacher(name)
    teachers = db.get_teachers()

    _NEW = "<< Add new teacher >>"
    labels = [_NEW] + [t["name"] for t in reversed(teachers)]
    chosen = fzf_select(labels, prompt="Select teacher> ")[0]

    if chosen == _NEW:
        name = input("  New teacher name: ").strip()
        if not name:
            print("Error: teacher name cannot be empty")
            sys.exit(1)
        existing = db.get_teacher_by_name(name)
        if existing:
            return existing["id"]
        return db.add_teacher(name)

    existing = db.get_teacher_by_name(chosen)
    if existing:
        return existing["id"]
    # Shouldn't happen, but recover gracefully
    return db.add_teacher(chosen)


# ---------------------------------------------------------------------------
# Episode directory management
# ---------------------------------------------------------------------------


def episode_holds_data(episode_dir: Path) -> bool:
    """True when ``episode_dir`` holds recorded robot data that must never be wiped.

    Recorded data is ``robot_data.npz`` or a non-empty ``cameras/*.svo2`` (the ZED
    SDK streams bytes into the SVO2 from the first grab, so a run that crashed
    mid-episode leaves video here even though it never wrote metadata.json), or a
    saved tactile take (``tactile/<sensor>/tactile.npz``).  A lone metadata.json
    or an empty ``cameras/`` directory carries no frames and does NOT count.
    """
    if (episode_dir / "robot_data.npz").exists():
        return True
    try:
        for svo in (episode_dir / "cameras").glob("*.svo2"):
            if svo.stat().st_size > 0:
                return True
        for take in (episode_dir / "tactile").glob("*/tactile.npz"):
            if take.stat().st_size > 0:
                return True
    except OSError:
        pass
    return False


def _next_recording_dir(task_dir: Path) -> Path:
    """Return a FRESH, EMPTY directory to record the next episode into.

    Called once per episode -- including inside the ``--session`` loops of
    ``run_recording`` and other recording loops -- and it re-reads
    the filesystem every time, so a session advances 0000, 0001, 0002, ...

    Reuse of an existing index is deliberately narrow: a directory is reclaimed
    only when it holds NO recorded data (a start that was aborted before a single
    frame landed).  A directory holding ``robot_data.npz`` or a non-empty SVO2 is
    never wiped and never written into, even when its metadata is absent or says
    ``complete=False``: removing a crashed run's directory would destroy its
    video, and collected robot data is unrecoverable.

    Raises:
        RuntimeError: when no empty directory could be allocated (e.g. a second
            recorder racing on the same task).  Failing loudly beats two
            recorders sharing one directory and one of the episodes being lost.
    """
    for _attempt in range(64):
        existing = sorted(
            (d for d in task_dir.iterdir() if d.is_dir() and d.name.isdigit()),
            key=lambda d: int(d.name),
        )

        if existing:
            last_dir = existing[-1]
            meta_file = last_dir / "metadata.json"
            is_incomplete = True
            if meta_file.exists():
                try:
                    with open(meta_file) as f:
                        meta = json.load(f)
                    is_incomplete = not meta.get("complete", False)
                except (OSError, ValueError):
                    # Unreadable/truncated metadata: treat as incomplete, but the
                    # data guard below still protects any frames it holds.
                    is_incomplete = True

            if is_incomplete and episode_holds_data(last_dir):
                print(
                    f"  REFUSING to reuse {last_dir}: not marked complete, but it "
                    f"already holds recorded data (a crashed or killed run). "
                    f"Preserving it and recording into the next index. Move it to "
                    f"the task's `_incomplete/` folder once you have looked at it."
                )
            elif is_incomplete:
                print(f"  Reclaiming empty incomplete recording: {last_dir}")
                shutil.rmtree(last_dir)
                try:
                    last_dir.mkdir()
                except FileExistsError:
                    continue
                return last_dir

        # Number the next episode AFTER the highest existing index (max+1), NOT
        # len(existing): if any earlier numbered dir was deleted (e.g. an appended
        # dagger round, or a discarded episode) the count-based name would collide
        # with a surviving dir and mkdir() would raise.
        next_num = int(existing[-1].name) + 1 if existing else 0
        episode_idx = f"{next_num:04d}"
        new_dir = task_dir / episode_idx
        try:
            # exist_ok is deliberately NOT passed: if anything else won the race
            # for this index, re-scan instead of sharing the directory.
            new_dir.mkdir()
        except FileExistsError:
            continue
        return new_dir

    raise RuntimeError(
        f"could not allocate an empty episode directory under {task_dir} after 64 "
        f"attempts; refusing to record into an existing one. Is another `rd record` "
        f"or recording loop running against the same --data-dir?"
    )


# ---------------------------------------------------------------------------
# S3 upload
# ---------------------------------------------------------------------------


def upload_to_s3(recording_dir: Path, bucket: str, prefix: str) -> None:
    """Upload one raw recording to ``s3://bucket/<prefix>/raw/<task>/<station>_<ts>/``.

    Mirrors the local ``data/`` layout stage-first (``raw`` beside ``processed``
    and ``shards``), matching ``rd upload`` and what S3 discovery scans.  The S3
    folder is named from metadata (not the local counter) so recordings of the
    same task from different machines never collide.
    """
    from raiden._config import S3_RAW_STAGE
    from raiden.s3_sync import recording_s3_name, upload_dir

    # recording_dir is data/raw/<task>/<recording>; on S3 the local counter is
    # replaced by a collision-proof name under <prefix>/raw/<task>/.
    raw_base = f"{prefix.rstrip('/')}/{S3_RAW_STAGE}"
    dest = f"{raw_base}/{recording_dir.parent.name}/{recording_s3_name(recording_dir)}"
    uploaded, skipped = upload_dir(
        recording_dir, bucket, dest, rel_base=recording_dir, episode_manifest=True
    )
    print(
        f"\n✓ Upload complete → s3://{bucket}/{dest}/ "
        f"({uploaded} uploaded, {skipped} skipped)"
    )


# ---------------------------------------------------------------------------
# Keyboard helper
# ---------------------------------------------------------------------------


def _update_viz_joints(viz, robot_controller: RobotController) -> None:
    """Feed follower joints to the live visualizer (no-op when viz is None).

    Same read teleop's status loop does at ~10 Hz next to live motors; the
    wait loops below call this so the overlay tracks the arms BETWEEN
    episodes too (wrist panels need FK of current joints for their pose)."""
    if viz is None:
        return
    try:
        positions = robot_controller.get_joint_positions()
        viz.update_joints(
            left_joint_pos=positions.get("follower_l"),
            right_joint_pos=positions.get("follower_r"),
        )
    except Exception:
        pass  # viz is best-effort


def _wait_for_enter_or_quit(
    robot_controller: RobotController,
    interface: TeleopInterface,
    viz=None,
) -> bool:
    """Wait for Enter/Space (proceed) or 'q' (quit session).

    Returns:
        True  — 'q' pressed or footpedal e-stop; caller should end the session.
        False — Enter/Space or footpedal left fired; caller should proceed.
    """
    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        while True:
            if robot_controller.session_estop_requested:
                return True
            if interface.poll(robot_controller):
                return False
            if select.select([sys.stdin], [], [], 0)[0]:
                ch = sys.stdin.read(1)
                if ch.lower() == "q":
                    return True
                if ch in ("\r", "\n", " "):
                    return False
            _update_viz_joints(viz, robot_controller)
            time.sleep(0.05)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)


def _wait_for_verdict(
    robot_controller: RobotController,
    interface: TeleopInterface,
    viz=None,
) -> Optional[str]:
    """After recording stops, wait for the user to mark success or failure.

    Inputs accepted:
      - Footpedal middle button → "success"
      - Footpedal right button  → "failure"
      - Leader arm top button   → "success"  (leader mode)
      - Leader arm bottom button→ "failure"  (leader mode)
      - VR X / Y (left)         → "success" / "failure"  (vr mode)
      - Enter key               → "success"
      - 'f' key                 → "failure"
      - Any other key / timeout → None (leaves status as "pending")

    Returns:
        "success", "failure", or None.
    """
    print("\n" + "-" * 60)
    print("  Mark this demonstration:")
    lines = []
    lines += ["    Middle pedal → success", "    Right pedal  → failure"]
    if interface.verdict_buttons is not None:
        success, failure = interface.verdict_buttons
        lines += [f"    {success:<13} → success", f"    {failure:<13} → failure"]
    lines += ["    Enter → success   f → failure   other key → skip"]
    print("\n".join(lines))
    print("-" * 60 + "\n")

    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        deadline = time.monotonic() + 30.0  # 30 s timeout
        while time.monotonic() < deadline:
            if interface.poll_success(robot_controller):
                return "success"
            if interface.poll_failure(robot_controller):
                return "failure"
            if select.select([sys.stdin], [], [], 0)[0]:
                ch = sys.stdin.read(1)
                if ch in ("\r", "\n"):
                    return "success"
                if ch.lower() == "f":
                    return "failure"
                return None
            if interface.supports_verdict_button:
                verdict = robot_controller.check_verdict_button()
                if verdict is not None:
                    return verdict
            _update_viz_joints(viz, robot_controller)
            time.sleep(0.05)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)

    return None  # timed out


def _wait_for_start_or_quit(
    robot_controller: RobotController,
    interface: TeleopInterface,
    viz=None,
) -> bool:
    """Wait for the start button (leader arm, VR A) or the 'q' key (quit session).

    Returns:
        True  — 'q' pressed or footpedal e-stop; caller should end the session.
        False — start button / footpedal left pressed; caller should start recording.
    """
    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        while True:
            if robot_controller.session_estop_requested:
                return True
            if interface.poll(robot_controller):
                return False
            if select.select([sys.stdin], [], [], 0)[0]:
                ch = sys.stdin.read(1)
                if ch.lower() == "q":
                    return True
            _update_viz_joints(viz, robot_controller)
            time.sleep(0.05)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def run_recording(
    s3_bucket: Optional[str],
    s3_prefix: str,
    interface: TeleopInterface,
    camera_config_file: str = CAMERA_CONFIG,
    calibration_file: str = CALIBRATION_FILE,
    arms: str = "bimanual",
    data_dir: str = "data",
    autocal: bool = True,
    visualize: bool = False,
    full_3d: bool = False,
    viz_width: int = 320,
    use_tactile: bool = True,
    tactile_config_file: str = TACTILE_CONFIG,
    tactile_preview: bool = False,
    task: str = "",
    teacher: str = "",
) -> None:
    """Run teleoperation with continuous demonstration recording.

    Cameras and robots are fully instantiated and torn down each episode so
    every demonstration starts from a clean state.

    - Press the leader button to START each episode; press again to STOP and save.
    - After each stop the system re-initializes and shows a READY prompt.
      Press the leader button to start the next episode, or 'q' to end the session.
    - Incomplete recordings (estop / Ctrl-C) are detected via the ``complete``
      flag in metadata.json and overridden on the next run.
    """
    print("\n" + "=" * 60)
    print("  DEMONSTRATION RECORDING")
    print("=" * 60 + "\n")

    # ── task and teacher selection (once per session) ────────────────────
    task_name, task_instruction = select_task(task)
    task_dir = Path(data_dir) / "raw" / task_name
    task_dir.mkdir(parents=True, exist_ok=True)

    teacher_id = select_teacher(teacher)

    print(f"\n  Task       : {task_name}")
    print(f"  Instruction: {task_instruction}\n")

    # ── snapshot camera config and look up latest calibration result ─────
    db = get_db()
    _teacher = db.get_teacher_by_id(teacher_id)
    teacher_name = _teacher["name"] if _teacher else None
    try:
        with open(camera_config_file) as _f:
            _cam_cfg_data = json.load(_f)
        camera_config_id = db.snapshot_camera_config(_cam_cfg_data, camera_config_file)
    except Exception:
        _cam_cfg_data = {}
        camera_config_id = db.snapshot_camera_config({}, camera_config_file)

    task_record = db.get_task_by_name(task_name)
    task_id = task_record["id"] if task_record else None

    latest_calib = db.get_latest_calibration_result()
    calibration_result_id = latest_calib["id"] if latest_calib else None

    def _copy_calibration(dest_dir: Path) -> None:
        calib_src = Path(calibration_file)
        if calib_src.exists():
            shutil.copy(calib_src, dest_dir / calib_src.name)
            print(f"✓ Calibration copied → {dest_dir / calib_src.name}")
        else:
            print(f"  Warning: calibration file not found at {calib_src}")

    # ── optional footpedal (once per session) ────────────────────────────
    interface.open()

    # ── scene/ego auto-calibration (once per session) ────────────────────
    # Scene cameras shake/drift (cm-scale over days, faster if bumped), and
    # every episode snapshots the calibration file — so refresh the scene/ego
    # extrinsics from the base boards before the recording cameras open.
    # ~9s, cameras only (runs at HD1080, closes before the HD720 open below),
    # non-fatal: any failure keeps the previous calibration.
    if autocal and "camera_calibration" in active_hardware().capabilities:
        print("Refreshing scene/ego calibration (autocal)...")
        from raiden.calibration.fidex import run_scene_autocal

        if run_scene_autocal(camera_config_file, calibration_file):
            latest_calib = db.get_latest_calibration_result()
            calibration_result_id = (
                latest_calib["id"] if latest_calib else calibration_result_id
            )

    # ── one-time camera + robot initialisation ───────────────────────────
    print("Initializing cameras...")
    try:
        cameras = load_cameras_from_config(camera_config_file)
    except Exception as e:
        print(f"Error initialising cameras: {e}")
        interface.close()
        return
    print(f"✓ {len(cameras)} camera(s) ready\n")

    # ── optional tactile sensors (once per session) ──────────────────────
    # On when tactile.json exists. A configured sensor that does not start
    # ends the session: recording without it by accident would lose data.
    tactile: Optional[TactileSensors] = None
    if use_tactile:
        try:
            tactile_cfg = load_tactile_config(tactile_config_file)
            if tactile_cfg is not None:
                hw = active_hardware()
                if "tactile" not in hw.capabilities:
                    print(f"  Note: tactile sensors are not available with {hw.name}\n")
                else:
                    tactile = hw.make_tactile(
                        config=tactile_cfg, config_path=tactile_config_file
                    )
                    tactile.open()
                    print(f"✓ {len(tactile.sensors)} tactile sensor(s) ready\n")
        except (TactileError, OSError, ValueError) as e:
            print(f"Error initialising tactile sensors: {e}")
            print("  Fix it, or run with --no-tactile to record without them.")
            if tactile is not None:
                tactile.close()
            for cam in cameras:
                cam.close()
            interface.close()
            return

    # Live tactile window (--tactile-preview): the sensor type's viewer, fed by
    # the sensors' own live frames, so it never touches the cameras or robot.
    tactile_viewer = None
    if tactile is not None and tactile_preview:
        from raiden.tactile.config import sensor_type

        tactile_viewer = sensor_type(tactile.kind).open_viewer(
            tactile, "rd record - tactile"
        )

    # ── optional live visualizer (once per session) ───────────────────────
    # Same view as `rd teleop --visualize`: camera panels with the calibrated
    # robot contour overlay + joint plots (--3d for the full 3D scene).
    # Between episodes a teleop-style stream loop grabs frames; during an
    # episode it is PAUSED (pause_event) and the recorder — which then owns
    # the grab loops — feeds the viewer instead, so the SVO capture never
    # races a second grabber.
    viz = None
    viz_pause = threading.Event()
    viz_stop = threading.Event()
    if visualize:
        from raiden.robot.teleop import _camera_stream_loop
        from raiden.visualizer import LiveVisualizer

        viz = LiveVisualizer(overlay_mode=not full_3d, stream_width=viz_width)
        viz.start(calibration_file=calibration_file)
        for _cam in cameras:
            threading.Thread(
                target=_camera_stream_loop,
                args=(_cam, viz, viz_stop, viz_width, viz_pause),
                daemon=True,
            ).start()

    def _viz_hand_over_cameras() -> None:
        """Pause the idle stream loops before the recorder starts grabbing.

        A stream thread may be blocked inside grab() when the flag is set;
        wait one frame period so it drains before the recorder's own grab
        threads spin up (two concurrent grab() calls on one ZED race)."""
        if viz is not None:
            viz_pause.set()
            time.sleep(0.15)

    # Signal handler updated each episode to point at the current controller.
    _active_ctrl: List[Optional[RobotController]] = [None]

    def emergency_stop(signum, frame):
        if _active_ctrl[0] is not None:
            _active_ctrl[0].emergency_stop()

    signal.signal(signal.SIGTERM, emergency_stop)
    signal.signal(signal.SIGINT, emergency_stop)

    # ── continuous episode loop ──────────────────────────────────────────
    # Cameras stay open for the whole session (SDK init is slow).
    # Robot controller is reinited each episode — keeping motor CAN threads
    # alive while idle causes DM4310 watchdog / loss-communication errors.
    last_saved_dir: Optional[Path] = None
    recorder: Optional[DemonstrationRecorder] = None
    robot_controller: Optional[RobotController] = None

    # Upload each episode to S3 on a background thread the moment it is saved,
    # so the (network-bound) upload overlaps with recording the next episode
    # instead of blocking the session.  Single worker → uploads stay ordered and
    # never contend for bandwidth.  Drained at teardown.
    from concurrent.futures import Future, ThreadPoolExecutor

    upload_pool: Optional[ThreadPoolExecutor] = (
        ThreadPoolExecutor(max_workers=1, thread_name_prefix="s3-upload")
        if s3_bucket
        else None
    )
    upload_futures: List["Future"] = []

    def _submit_upload(saved_dir: Path) -> None:
        """Queue a recording for background S3 upload (no-op if S3 disabled)."""
        if upload_pool is None:
            return

        def _task() -> None:
            try:
                upload_to_s3(saved_dir, s3_bucket, s3_prefix)
            except Exception as e:
                print(f"\n⚠ S3 upload failed for {saved_dir}: {e}")
                print("  Recording is saved locally; retry later with 'rd upload'.")

        upload_futures.append(upload_pool.submit(_task))

    use_right = arms == "bimanual"
    use_left = True

    init_error: Optional[Exception] = None
    try:
        while True:
            recorder = None

            # ── per-episode: init robots ──────────────────────────────────
            robot_controller = RobotController(
                use_right_leader=interface.uses_leaders and use_right,
                use_left_leader=interface.uses_leaders and use_left,
                use_right_follower=use_right,
                use_left_follower=use_left,
            )
            _active_ctrl[0] = robot_controller

            try:
                robot_controller.setup_for_teleop_recording()
            except Exception as e:
                print(f"Error initialising robots: {e}")
                init_error = e
                break

            # Setup interface (warmup IK, attach devices, etc.)
            interface.setup(robot_controller)

            # Flush stdout so any SDK log output has time to drain before
            # printing the READY banner.
            sys.stdout.flush()
            time.sleep(0.1)

            # ── wait to start ────────────────────────────────────────────
            print("\n" + "=" * 60)
            print("  READY")
            print("=" * 60)
            print(f"\n  Data dir   : {task_dir}")
            if interface.waits_for_button_start:
                print(f"\n  Press {interface.start_button} or left pedal to START.")
            else:
                print("\n  Press Enter or left pedal to START recording.")
            print("  Press 'q' to end session.\n")
            print("=" * 60 + "\n")

            if interface.waits_for_button_start:
                quit_session = _wait_for_start_or_quit(robot_controller, interface, viz)
            else:
                quit_session = _wait_for_enter_or_quit(robot_controller, interface, viz)
            if quit_session:
                print("\nEnding session.\n")
                robot_controller.shutdown()
                _active_ctrl[0] = None
                robot_controller = None
                break

            # ── start episode ────────────────────────────────────────────
            recording_dir = _next_recording_dir(task_dir)
            print(f"\n  Output: {recording_dir}")

            recorder = DemonstrationRecorder(
                cameras=cameras,
                robot_controller=robot_controller,
                recording_dir=recording_dir,
                task_name=task_name,
                task_instruction=task_instruction,
                interface=interface,
                teacher_name=teacher_name,
                camera_config=_cam_cfg_data,
                viz=viz,
                tactile=tactile,
                tactile_viewer=tactile_viewer,
            )
            # Zero the tactile sensors now, at the press, before teleop starts
            # moving the arms and before the cameras start.
            recorder.start_tactile()
            interface.start(robot_controller)
            _viz_hand_over_cameras()
            recorder.start_recording()
            robot_controller.enable_estop()
            interface.set_active_recording(robot_controller)

            # ── wait for stop ────────────────────────────────────────────
            forced_failure = False
            forced_success = False

            needs_stdin = not interface.waits_for_button_start
            fd = sys.stdin.fileno()
            old_settings = termios.tcgetattr(fd) if needs_stdin else None
            if needs_stdin:
                tty.setcbreak(fd)
            try:
                while True:
                    if robot_controller.session_estop_requested:
                        break
                    if interface.poll_success(robot_controller):
                        forced_success = True
                        break
                    if interface.poll_failure(robot_controller):
                        forced_failure = True
                        break
                    if needs_stdin:
                        if select.select([sys.stdin], [], [], 0)[0]:
                            ch = sys.stdin.read(1)
                            if ch in ("\r", "\n", " "):
                                break
                    else:
                        if interface.poll(robot_controller):
                            break
                    time.sleep(0.05)
            finally:
                if old_settings is not None:
                    termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)

            interface.set_active_recording(None)
            estop = robot_controller.session_estop_requested

            # ── verdict phase (arms still active, before shutdown) ────────
            if estop or forced_failure:
                verdict: Optional[str] = "failure"
            elif forced_success:
                verdict = "success"
            else:
                verdict = _wait_for_verdict(robot_controller, interface, viz)

            # Status written into metadata.json must match the DB row below so
            # the DB can be rebuilt from S3 (see import_new_s3_demonstrations).
            status = verdict if verdict is not None else "pending"

            # ── stop episode (shuts down robots, keeps cameras open) ──────
            saved_dir = recorder.stop_recording(complete=not estop, status=status)
            recorder = None
            _active_ctrl[0] = None
            robot_controller = None  # shut down inside stop_recording
            viz_pause.clear()  # recorder grab loops are gone; resume streaming

            _copy_calibration(saved_dir)

            if estop:
                if task_id is not None:
                    demo_id = db.add_demonstration(
                        teacher_id=teacher_id,
                        task_id=task_id,
                        raw_data_path=str(saved_dir),
                        camera_config_id=camera_config_id,
                        calibration_result_id=calibration_result_id,
                        control=interface.name,
                    )
                    db.update_demonstration(demo_id, status=status, converted=False)
                print("\nRecording aborted — marked as failure.\n")
                break

            last_saved_dir = saved_dir
            _submit_upload(saved_dir)

            # ── record demonstration in DB ───────────────────────────────
            if task_id is not None:
                demo_id = db.add_demonstration(
                    teacher_id=teacher_id,
                    task_id=task_id,
                    raw_data_path=str(saved_dir),
                    camera_config_id=camera_config_id,
                    calibration_result_id=calibration_result_id,
                    control=interface.name,
                )
                db.update_demonstration(demo_id, status=status, converted=False)
                if verdict:
                    print(f"  Demonstration marked as: {verdict}")

            print(f"✓ Recording saved to: {saved_dir}\n")
            # Loop back — cameras stay open, robots reinited next iteration.

    except KeyboardInterrupt:
        print("\nCancelled by user.")
        if recorder is not None and recorder.is_recording:
            saved_dir = recorder.stop_recording(complete=False)
            _copy_calibration(saved_dir)
            robot_controller = None
        elif robot_controller is not None:
            robot_controller.shutdown()
            robot_controller = None
    except Exception as e:
        print(f"\nError during recording: {e}")
        if recorder is not None and recorder.is_recording:
            saved_dir = recorder.stop_recording(complete=False)
            _copy_calibration(saved_dir)
            robot_controller = None
        elif robot_controller is not None:
            robot_controller.shutdown()
            robot_controller = None
    finally:
        # ── session teardown ──────────────────────────────────────────────
        # Robots are shut down per-episode; only cameras and interface remain.
        if robot_controller is not None:
            robot_controller.shutdown()
        viz_stop.set()
        if viz is not None:
            time.sleep(0.15)  # let stream loops drain their current grab()
            viz.stop()
        for cam in cameras:
            cam.close()
        if tactile_viewer is not None:
            tactile_viewer.close()
        if tactile is not None:
            tactile.close()
        interface.close()

    # ── drain background S3 uploads ──────────────────────────────────────
    # Most episodes uploaded while the session was still running; wait here for
    # any still in flight (typically just the final episode).
    if upload_pool is not None:
        pending = sum(1 for f in upload_futures if not f.done())
        if pending:
            print(f"\nWaiting for {pending} S3 upload(s) to finish...")
        upload_pool.shutdown(wait=True)

    if last_saved_dir:
        print(f"\n✓ Done.  Last recording at: {last_saved_dir}")
        print("  Run 'rd convert --out <dataset>' to write a LeRobot dataset.\n")
    else:
        print("\n✓ Done (no recordings saved).\n")
    if init_error is not None:
        sys.exit(f"rd record: the robots did not start: {init_error}")
