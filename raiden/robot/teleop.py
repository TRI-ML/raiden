"""Bimanual teleoperation implementation"""

import os
import signal
import sys
import threading
import time
from typing import List, Optional

from raiden.control import TeleopInterface, build_interface
from raiden.robot.controller import RobotController


def _camera_stream_loop(
    cam,
    viz,
    stop_event: threading.Event,
    stream_width: int = 320,
    pause_event: Optional[threading.Event] = None,
) -> None:
    """Background thread: grab frames from one camera and stream to visualizer at ~10 FPS.

    Frames are resized to ``stream_width`` preserving the source aspect ratio
    (the old fixed 320x240 squashed 16:9 HD720 frames into 4:3).

    ``pause_event``: while set, the loop stops calling ``grab()`` entirely —
    used by ``rd record`` where the episode recorder owns the grab loop and a
    second grabber would race the SVO capture."""
    import cv2

    count = 0
    while not stop_event.is_set():
        if pause_event is not None and pause_event.is_set():
            time.sleep(0.1)
            continue
        if not cam.grab():
            continue
        count += 1
        # Log every 3rd frame (~10 FPS from 30 FPS source), drain the rest
        if count % 3 != 0:
            continue
        frame = cam.get_frame()
        h, w = frame.color.shape[:2]
        sw = int(stream_width)
        sh = int(round(sw * h / w))
        small = cv2.resize(frame.color, (sw, sh), interpolation=cv2.INTER_AREA)
        rgb = small[:, :, ::-1]
        viz.update_camera(cam.name, rgb, depth=frame.depth)


def run_bimanual_teleop(
    bilateral_kp: float = 0.0,
    control: str = "leader",
    spacemouse_path_r: str = "/dev/hidraw4",
    spacemouse_path_l: str = "/dev/hidraw5",
    vel_scale: float = 0.12,
    rot_scale: float = 3.0,
    invert_rotation: bool = False,
    vr_source: str = "quest",
    vr_scale: float = 1.0,
    arms: str = "bimanual",
    visualize: bool = False,
    viz_port: int = 9877,
    calibration_file: Optional[str] = None,
    full_3d: bool = False,
    camera_config_file: Optional[str] = None,
    viz_width: int = 320,
):
    """Run the bimanual teleoperation system"""

    use_right = arms == "bimanual"
    use_left = True

    interface: TeleopInterface = build_interface(
        control,
        spacemouse_path_r=spacemouse_path_r,
        spacemouse_path_l=spacemouse_path_l,
        vel_scale=vel_scale,
        rot_scale=rot_scale,
        invert_rotation=invert_rotation,
        vr_source=vr_source,
        vr_scale=vr_scale,
        arms=arms,
    )

    robot_controller = RobotController(
        use_right_leader=interface.uses_leaders and use_right,
        use_left_leader=interface.uses_leaders and use_left,
        use_right_follower=use_right,
        use_left_follower=use_left,
    )

    interface.open()

    viz = None
    cameras: List = []
    cam_stop_event = threading.Event()

    # Open cameras BEFORE initializing robot arms to avoid USB bandwidth
    # contention causing CAN bus timeouts on the motors.
    if visualize:
        from raiden.recorder import load_cameras_from_config
        from raiden.visualizer import LiveVisualizer

        try:
            # Depth (pointclouds) only in the full-3D view; the default
            # contour view doesn't need NEURAL depth.
            cameras = load_cameras_from_config(enable_depth=full_3d)
        except Exception as e:
            print(f"  Warning: could not open cameras for visualization: {e}")

    def _update_viz():
        """Stream current joint positions to visualizer."""
        if viz is None:
            return
        positions = robot_controller.get_joint_positions()
        viz.update_joints(
            left_joint_pos=positions.get("follower_l"),
            right_joint_pos=positions.get("follower_r"),
        )

    try:

        def signal_handler(signum, frame):
            robot_controller.emergency_stop()

        signal.signal(signal.SIGTERM, signal_handler)
        signal.signal(signal.SIGINT, signal_handler)

        robot_controller.setup_for_teleop_recording()
        robot_controller.enable_estop()

        interface.setup(robot_controller)
        interface.start(robot_controller)

        # --visualize           = camera panels with the robot contour overlay
        #                         (calibration check) + joint plots.
        # --visualize --full-3d = additionally the 3D scene: pointclouds,
        #                         robot mesh, camera frustums.
        if visualize:
            viz = LiveVisualizer(
                web_port=viz_port, overlay_mode=not full_3d, stream_width=viz_width
            )
            viz.start(calibration_file=calibration_file)

            for cam in cameras:
                threading.Thread(
                    target=_camera_stream_loop,
                    args=(cam, viz, cam_stop_event, viz_width),
                    daemon=True,
                ).start()

        print(interface.banner)

        while True:
            if robot_controller.session_estop_requested:
                print("\n[FootPedal] Returning arms to home and exiting.")
                break
            if interface.poll(robot_controller):
                time.sleep(0.5)  # debounce
                break
            _update_viz()
            time.sleep(0.1)

        interface.stop(robot_controller)
        robot_controller.shutdown()

        cam_stop_event.set()
        if viz:
            viz.stop()
        for cam in cameras:
            cam.close()

        print("\nTeleoperation session ended.")

    except Exception as e:
        print(f"\nError: {e}")

        cam_stop_event.set()
        if robot_controller and robot_controller.has_robots():
            robot_controller.emergency_stop()

        sys.exit(1)
    finally:
        interface.close()
        os._exit(0)
