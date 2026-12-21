"""The hardware backend contract and the physical-station implementation."""

from __future__ import annotations

import socket
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping

if TYPE_CHECKING:
    from i2rt.robots.robot import Robot
    from i2rt.robots.utils import GripperType

    from raiden.cameras.base import Camera
    from raiden.tactile.base import TactileSensors

#: Methods Raiden calls on an arm returned by :meth:`HardwareBackend.make_arm`.
#: They follow i2rt's ``Robot`` protocol; joint vectors hold six arm joints and,
#: for followers, one normalized gripper value (1 open, 0 closed). Leader arms
#: are wrapped in ``YAMLeaderRobot`` and must be i2rt ``MotorChainRobot``s
#: (teaching-handle encoder on ``motor_chain``, gains in ``_kp``/``_kd``).
ARM_METHODS = (
    "num_dofs",
    "get_joint_pos",
    "get_joint_state",
    "command_joint_pos",
    "get_observations",
    "get_robot_info",
    "update_kp_kd",
    "close",
)


class HardwareBackend:
    """Everything Raiden needs from the physical world.

    Subclasses override what differs from a real station. A backend is created
    once per process, before any station module is imported, so
    :meth:`config_dir` can redirect configuration, calibration and the
    recording database.
    """

    #: Short identifier recorded in every episode's metadata.
    name: str = "base"
    #: Optional features, e.g. ``"camera_calibration"`` for board-based
    #: auto-calibration of the scene cameras, or ``"tactile"`` for
    #: :meth:`make_tactile`.
    capabilities: frozenset[str] = frozenset()
    #: ``rd`` subcommands that make sense with this backend; ``None`` = all.
    supported_commands: frozenset[str] | None = None
    #: Prefix for S3 stages (``<namespace>/raw/...``) so data from this
    #: backend never mixes with physical recordings. ``None`` = no prefix.
    data_namespace: str | None = None

    def config_dir(self) -> Path | None:
        """Configuration directory to use instead of ``~/.config/raiden``."""
        return None

    def station_name(self) -> str:
        """Name of this collection station, unique across machines."""
        return socket.gethostname().strip() or "unknown"

    def missing_can_interfaces(self, interfaces: Sequence[str]) -> list[str]:
        """Return the CAN interfaces from ``interfaces`` that are unavailable."""
        raise NotImplementedError

    def make_arm(
        self, *, role: str, side: str, channel: str, gripper_type: GripperType
    ) -> Robot:
        """Create one arm.

        Args:
            role: ``"follower"`` or ``"leader"``.
            side: ``"left"`` or ``"right"``.
            channel: CAN interface the station would use, e.g. ``can_follower_l``.
            gripper_type: i2rt ``GripperType`` the station would use.
        """
        raise NotImplementedError

    def make_camera(
        self, *, name: str, camera_type: str, serial: Any, fps: int
    ) -> Camera:
        """Create one camera from its ``camera.json`` entry; do not open it."""
        raise NotImplementedError

    def make_tactile(
        self, *, config: Mapping[str, Any], config_path: str
    ) -> TactileSensors:
        """Create the tactile sensors from ``tactile.json``; do not open them.

        Only called when ``"tactile"`` is in :attr:`capabilities`.

        Args:
            config: The parsed ``tactile.json``.
            config_path: Where it was read from (the sidecar reads it too).
        """
        raise NotImplementedError

    def provenance(self) -> Mapping[str, Any]:
        """Identity of this backend, recorded in each episode's metadata."""
        return {"backend": self.name}

    def teleop_pad(self):
        """The backend's on-screen teleop device, or None (a physical station has none).

        ``--control viser`` drives the followers from it: a gizmo per arm in the
        backend's 3D view, a gripper slider per arm and buttons standing in for a
        foot pedal. Poses are 4x4 in the view's world frame:

        - ``enable(sides)`` / ``disable()``: show or remove the gizmos and panel
        - ``state()``: ``{"poses": {side: (pose, version, dragging)},
          "grip": {side: value}, "events": {name: count}}``; ``version`` grows
          with each drag, and the events (``trigger``, ``success``, ``failure``,
          ``home``) count button presses
        - ``show(side, pose)``: move a gizmo (to where its arm is)
        - ``set_grip(side, value)``: move a gripper slider
        """
        return None

    def grasp_pose(self, side: str, joints: Sequence[float]):
        """World pose (4x4) of ``side``'s grasp point with its arm at ``joints``
        (six arm joints), in the frame of :meth:`teleop_pad`'s poses."""
        raise NotImplementedError

    def close(self) -> None:
        """Release backend resources at process exit; repeated calls are safe."""


class StationBackend(HardwareBackend):
    """A physical YAM station: arms over CAN, ZED and RealSense cameras, and
    tactile sensors (raiden.tactile)."""

    name = "station"
    capabilities = frozenset({"camera_calibration", "tactile"})

    def missing_can_interfaces(self, interfaces: Sequence[str]) -> list[str]:
        from raiden.robot.controller import check_can_interface

        return [name for name in interfaces if not check_can_interface(name)]

    def make_arm(
        self, *, role: str, side: str, channel: str, gripper_type: GripperType
    ) -> Robot:
        from i2rt.robots.get_robot import get_yam_robot

        return get_yam_robot(
            channel=channel, gripper_type=gripper_type, zero_gravity_mode=False
        )

    def make_camera(
        self, *, name: str, camera_type: str, serial: Any, fps: int
    ) -> Camera:
        if camera_type == "zed":
            from raiden.cameras.zed import ZedCamera

            return ZedCamera(name, int(serial), fps=fps)
        if camera_type == "realsense":
            from raiden.cameras.realsense import RealSenseCamera

            return RealSenseCamera(name, str(serial), fps=fps)
        raise ValueError(
            f"Unknown camera type '{camera_type}' for camera '{name}'. "
            "Supported types: 'zed', 'realsense'"
        )

    def make_tactile(
        self, *, config: Mapping[str, Any], config_path: str
    ) -> TactileSensors:
        from raiden.tactile.config import make_tactile_sensors

        return make_tactile_sensors(dict(config), config_path)
