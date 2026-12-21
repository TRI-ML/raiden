"""The robot model files Raiden draws and solves with, by logical name.

Code asks this module for a model file instead of building a path into the source tree:

* ``arm_xml()``, ``arm_urdf()``, ``arm_mesh_dir()``: i2rt's YAM arm, from the installed ``i2rt`` package.
* ``gripper_xml()``: i2rt's linear-4310 gripper (housing, carriages and stock jaws), from ``i2rt`` too.
* ``path(kind, part)``: the files that ship with Raiden, listed in ``PARTS``: the Fin-Ray parts, the ZED Mini wrist
  cameras and their mounts, and the v3 base boards with their marker sheets. Each directory's README says where its
  files come from and how they are placed.
* ``GRIPPERS``: the grippers an arm can carry and what differs between them. ``raiden._config.gripper()`` says which
  one this rig's arms carry.

The files sit next to this module, inside the ``raiden`` package, so a wheel or a ``uv tool`` install carries them.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

MODELS_DIR = Path(__file__).resolve().parent

#: kind -> part -> file, relative to ``MODELS_DIR``.
PARTS: Dict[str, Dict[str, str]] = {
    # The Fin-Ray parts that replace i2rt's stock jaws on each carriage (finray/README.md).
    "finray": {
        "carriage_left": "finray/i2rt_carriage_left_extracted.stl",
        "carriage_right": "finray/i2rt_carriage_right_extracted.stl",
        "adapter": "finray/finray_adapter_mated.stl",
        "finger": "finray/finray_mated.stl",
    },
    # Each arm's ZED Mini wrist camera and its mount, on link 6 (wristcam/README.md).
    "wristcam": {
        "camera": "wristcam/zed_mini.stl",
        "mount_left": "wristcam/zed_mounter_left.stl",
        "mount_right": "wristcam/zed_mounter_right.stl",
    },
    # The v3 base boards, each mesh in its marker's ArUco frame, and the marker sheets printed on them, 93.54 mm
    # across at their 326 dpi (base_board_v3/README.md; the grids are raiden.calibration.boards).
    "board": {
        "left": "base_board_v3/yam_base_board_v3_left.stl",
        "right": "base_board_v3/yam_base_board_v3_right.stl",
        "marker_left": "base_board_v3/marker_sheet_left.png",
        "marker_right": "base_board_v3/marker_sheet_right.png",
    },
}


def path(kind: str, part: str) -> Path:
    """The file of one shipped model part, e.g. ``path("board", "left")``.

    Raises:
        KeyError: no such part in ``PARTS``.
    """
    try:
        relative = PARTS[kind][part]
    except KeyError:
        known = ", ".join(f"{k}/{p}" for k, parts in PARTS.items() for p in parts)
        raise KeyError(f"No robot model part {kind}/{part} (known: {known})") from None
    return MODELS_DIR / relative


def arm_xml() -> str:
    """i2rt's YAM arm (MJCF), without a gripper."""
    from i2rt.robots.utils import ARM_YAM_XML_PATH

    return ARM_YAM_XML_PATH


def arm_urdf() -> str:
    """i2rt's YAM arm as a URDF (next to its MJCF), the model the IK (pyroki) loads."""
    return str(Path(arm_xml()).with_suffix(".urdf"))


def arm_mesh_dir() -> str:
    """The directory the arm URDF's ``package://assets/`` meshes resolve to."""
    return str(Path(arm_xml()).parent / "assets")


def gripper_xml() -> str:
    """i2rt's linear-4310 gripper (MJCF): link 6 with the gripper housing, both carriages and the stock jaws.

    Both grippers in ``GRIPPERS`` are built on it."""
    from i2rt.robots.utils import GRIPPER_LINEAR_4310_PATH

    return GRIPPER_LINEAR_4310_PATH


@dataclass(frozen=True)
class Gripper:
    """A gripper a YAM arm can carry.

    Both ride i2rt's linear-4310 gripper, with the same motor, carriages, stroke and command (1 open, 0 closed). So
    the arm's kinematics, its FK sites and the recorded joint and end-effector streams are the same for both. Only the
    jaws differ, and with them where the fingertips are.
    """

    name: str
    title: str
    #: Distance from the flange (tcp_site) along the gripper axis to the point between the jaws that VR teleop moves
    #: with the hand, so turning the hand turns the gripper about what it holds. Fin-Ray: 3.6 mm inside the fingertips
    #: (148.3 mm out); stock jaws: i2rt's own grasp_site, 10 mm inside the jaw tips (144.7 mm out).
    grasp_point_m: float
    #: The ``PARTS`` kind whose parts replace i2rt's stock jaws, or None to keep them.
    jaws: Optional[str] = None


GRIPPERS: Dict[str, Gripper] = {
    "finray": Gripper(
        name="finray",
        title="Fin-Ray fingers on i2rt's linear-4310 carriages",
        grasp_point_m=0.1447,
        jaws="finray",
    ),
    "linear_4310": Gripper(
        name="linear_4310",
        title="i2rt's stock linear-4310 parallel jaws",
        grasp_point_m=0.1347,  # i2rt's own grasp_site
    ),
}
DEFAULT_GRIPPER = "finray"
