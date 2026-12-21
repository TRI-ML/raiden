"""Controllers: the input devices that drive the follower arms (``--control``).

Each controller is a :class:`TeleopInterface` in its own module or package:

==============  =============================================  ==============
``--control``   Device                                         Extra
==============  =============================================  ==============
``leader``      YAM teaching handles (leader arms over CAN)    —
``spacemouse``  3Dconnexion SpaceMouse, end-effector velocity  —
``gello``       Passive Dynamixel GELLO leaders                ``gello``
``vr``          VR hand controllers (Meta Quest over USB)      ``quest``
``viser``       Mouse gizmos in the backend's 3D view (--sim)  —
==============  =============================================  ==============

Controllers with optional dependencies are imported only when selected, so a base
install runs every other controller.
"""

from typing import Literal

from raiden.control.base import TeleopInterface
from raiden.control.spacemouse import SpaceMouseInterface
from raiden.control.yam import YAMInterface

#: The ``--control`` choices, in the order the CLI lists them.
ControlMode = Literal["leader", "spacemouse", "gello", "vr", "viser"]
CONTROLLERS = ("leader", "spacemouse", "gello", "vr", "viser")

__all__ = [
    "CONTROLLERS",
    "ControlMode",
    "GelloInterface",
    "SpaceMouseInterface",
    "TeleopInterface",
    "VRInterface",
    "ViserInterface",
    "YAMInterface",
    "build_interface",
]


def __getattr__(name: str):
    # GelloInterface and VRInterface load their packages (and optional
    # dependencies) only when asked for.
    if name == "GelloInterface":
        from raiden.control.gello import GelloInterface

        return GelloInterface
    if name == "VRInterface":
        from raiden.control.vr import VRInterface

        return VRInterface
    if name == "ViserInterface":
        from raiden.control.viser import ViserInterface

        return ViserInterface
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def build_interface(
    control: str,
    spacemouse_path_r: str = "/dev/hidraw7",
    spacemouse_path_l: str = "/dev/hidraw6",
    vel_scale: float = 0.07,
    rot_scale: float = 0.8,
    invert_rotation: bool = False,
    vr_source: str = "quest",
    vr_scale: float = 1.0,
    arms: str = "bimanual",
) -> TeleopInterface:
    """Construct the controller named ``control`` from CLI-style arguments.

    Options belong to one controller each (``spacemouse_*``/``*_scale``/
    ``invert_rotation``: SpaceMouse; ``vr_*``: VR); ``arms`` tells GELLO which
    leaders to open.
    """
    if control not in CONTROLLERS:
        raise ValueError(
            f"Unknown controller {control!r}; choose one of {', '.join(CONTROLLERS)}"
        )
    if control == "spacemouse":
        return SpaceMouseInterface(
            path_r=spacemouse_path_r,
            path_l=spacemouse_path_l,
            vel_scale=vel_scale,
            rot_scale=rot_scale,
            invert_rotation=invert_rotation,
        )
    if control == "gello":
        from raiden.control.gello import GelloInterface

        return GelloInterface(
            sides=("left", "right") if arms == "bimanual" else ("left",)
        )
    if control == "vr":
        from raiden.control.vr import VRInterface

        return VRInterface(source_name=vr_source, scale=vr_scale)
    if control == "viser":
        from raiden.control.viser import ViserInterface

        return ViserInterface()
    return YAMInterface()
