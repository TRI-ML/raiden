"""The YAM models Raiden builds from i2rt's arm and gripper (written to /tmp/ once per variant, cached).

Files resolve through ``raiden.robot_models``."""

import functools
import tempfile
import xml.etree.ElementTree as ET
from typing import Optional

from i2rt.robots.utils import combine_arm_and_gripper_xml

from raiden import robot_models

# The Fin-Ray parts on i2rt's linear-4310 finger bodies (tip_left / tip_right), each STL in its own frame, placed where
# raiden-sim's yam_pro_finray has them at home (q = 0, fingers closed) with the arm bases identified (raiden-sim-assets
# 6b2a143, robots/yam_pro_finray). That is the placement the stations' wrist hand-eyes were fitted with (station-calib,
# boards + fingers), so the wrist views line up: 2-13 px (HD720) on the six wrist cameras, 2026-11-18. It sits a few mm
# off i2rt's own carriage (YAM vs YAM-Pro at home); if the hand-eyes are ever re-fitted through this model, mounting the
# parts on the carriage instead (its STL is already in the finger body's frame) is the consistent choice.
_FINRAY_PARTS = {
    "tip_left": (
        (
            "carriage_left",
            (0.002734368, -0.001000323, 0.003587941),
            (1, -2.121e-06, -7.95e-07, -5.32e-07),
            (0.12, 0.12, 0.12, 1),
        ),
        (
            "adapter",
            (0.164649015, -0.141108419, -0.038748698),
            (0.500000276, -0.49999893, -0.500001192, -0.499999603),
            (0.05, 0.05, 0.05, 1),
        ),
        (
            "finger",
            (0.164649015, -0.141108419, -0.038748698),
            (0.500000276, -0.49999893, -0.500001192, -0.499999603),
            (0.573, 0.584, 0.604, 1),
        ),
    ),
    "tip_right": (
        (
            "carriage_right",
            (-0.001000702, 0.002734543, -0.003587754),
            (1, -7.95e-07, -2.121e-06, 5.32e-07),
            (0.12, 0.12, 0.12, 1),
        ),
        (
            "adapter",
            (0.139106886, 0.164648441, -0.045925411),
            (0.707105281, -1.685e-06, -0.707108281, 2.438e-06),
            (0.05, 0.05, 0.05, 1),
        ),
        (
            "finger",
            (0.139106886, 0.164648441, -0.045925411),
            (0.707105281, -1.685e-06, -0.707108281, 2.438e-06),
            (0.573, 0.584, 0.604, 1),
        ),
    ),
}

# Each arm's ZED Mini wrist camera and its mount, on i2rt's link_6 (the gripper housing), placed like the Fin-Ray parts:
# where raiden-sim's yam_pro_finray has them at home with the arm bases identified (raiden-sim-assets 0.3.0,
# robots/yam_pro_finray, geoms wristcam_mount_* / wristcam_body_*). The two arms' mounts are different parts, so each
# arm gets its own. Their geoms are named WRIST_CAMERA_GEOM_PREFIX + mesh: a view from that camera leaves them out (it
# sits inside the body, and the real one never sees its own mount).
WRIST_CAMERA_GEOM_PREFIX = "wristcam_"
_WRISTCAM_PARTS = {
    "left": (
        (
            "mount_left",
            (-0.003245625, -0.021784136, -0.045170501),
            (0.707108281, -9.38e-07, 1.85e-07, 0.707105281),
        ),
        (
            "camera",
            (-0.139029343, 0.060046537, 0.015967225),
            (-0.676208154, -0.206737542, 0.206739493, 0.676210694),
        ),
    ),
    "right": (
        (
            "mount_right",
            (-0.004003414, 0.044172969, 0.019084394),
            (-1.85e-07, -0.707105281, 0.707108281, -9.38e-07),
        ),
        (
            "camera",
            (-0.139789749, -0.037661473, 0.007498379),
            (0.676210694, -0.206739493, -0.206737542, 0.676208154),
        ),
    ),
}
_WRISTCAM_RGBA = (0.05, 0.05, 0.06, 1)

# Parts that replace i2rt's stock jaws, by robot_models.Gripper.jaws.
_JAW_PARTS = {"finray": _FINRAY_PARTS}


@functools.lru_cache(maxsize=1)
def get_yam_4310_linear_xml_path() -> str:
    """Return path to a combined YAM arm + linear-4310 gripper XML (written to /tmp/)."""
    return combine_arm_and_gripper_xml(
        robot_models.arm_xml(), robot_models.gripper_xml()
    )


def _add_geom(body, name, mesh, pos, quat, rgba) -> None:
    ET.SubElement(
        body,
        "geom",
        name=name,
        type="mesh",
        mesh=mesh,
        pos=" ".join(f"{v:.12g}" for v in pos),
        quat=" ".join(f"{v:.12g}" for v in quat),
        rgba=" ".join(f"{v:g}" for v in rgba),
        contype="0",
        conaffinity="0",
    )


def get_yam_xml_path(
    gripper: Optional[str] = None, wrist_camera: Optional[str] = None
) -> str:
    """The YAM arm with ``gripper`` (a ``raiden.robot_models.GRIPPERS`` name; None = this rig's,
    ``raiden._config.gripper()``), for drawing it.

    Both grippers are i2rt's YAM + linear-4310 model: ``linear_4310`` keeps i2rt's stock jaws, ``finray`` replaces
    each jaw's mesh with the Fin-Ray parts (carriage, adapter and finger on each slide). With ``wrist_camera``
    ("left" or "right"), that arm's ZED Mini wrist camera and its mount are on link_6 (the gripper housing, the same
    for both). Bodies, joints and sites are always those of ``get_yam_4310_linear_xml_path``, so the kinematics are
    i2rt's. Written to /tmp/ once per variant."""
    if gripper is None:
        from raiden._config import gripper as configured

        gripper = configured()
    if gripper not in robot_models.GRIPPERS:
        raise ValueError(
            f"gripper must be one of {tuple(robot_models.GRIPPERS)}, got {gripper!r}"
        )
    if wrist_camera not in (None, "left", "right"):
        raise ValueError(
            f"wrist_camera must be None, 'left' or 'right', got {wrist_camera!r}"
        )
    if robot_models.GRIPPERS[gripper].jaws is None and wrist_camera is None:
        return get_yam_4310_linear_xml_path()  # i2rt's model as it is
    return _build_xml(gripper, wrist_camera)


def get_yam_4310_finray_xml_path(wrist_camera: Optional[str] = None) -> str:
    """``get_yam_xml_path("finray", wrist_camera)``: the stations' gripper."""
    return get_yam_xml_path("finray", wrist_camera)


@functools.lru_cache(maxsize=None)
def _build_xml(gripper: str, wrist_camera: Optional[str]) -> str:
    jaws = robot_models.GRIPPERS[gripper].jaws
    jaw_parts = _JAW_PARTS[jaws] if jaws else {}
    tree = ET.parse(get_yam_4310_linear_xml_path())
    root = tree.getroot()
    asset = root.find("asset")
    if asset is None:
        asset = ET.SubElement(root, "asset")
    # Each part's mesh and geom are named after its file (finray_mated, tip_left_finray_mated, ...).
    files = {
        part: robot_models.path(jaws, part)
        for part in {p[0] for parts in jaw_parts.values() for p in parts}
    }
    for part, file in sorted(files.items(), key=lambda kv: kv[1].stem):
        ET.SubElement(asset, "mesh", name=f"{jaws}_{file.stem}", file=str(file))
    if wrist_camera is not None:
        link6 = next((b for b in root.iter("body") if b.get("name") == "link_6"), None)
        if link6 is None:
            raise RuntimeError(
                "i2rt's linear-4310 model has no link_6 body: cannot mount the wrist camera"
            )
        for part, pos, quat in _WRISTCAM_PARTS[wrist_camera]:
            file = robot_models.path("wristcam", part)
            mesh = file.stem
            ET.SubElement(asset, "mesh", name=f"wristcam_{mesh}", file=str(file))
            _add_geom(
                link6,
                WRIST_CAMERA_GEOM_PREFIX + mesh,
                f"wristcam_{mesh}",
                pos,
                quat,
                _WRISTCAM_RGBA,
            )
    found = set()
    for body in root.iter("body"):
        parts = jaw_parts.get(body.get("name"))
        if parts is None:
            continue
        found.add(body.get("name"))
        for geom in [
            g for g in body.findall("geom") if g.get("mesh") or g.get("type") == "mesh"
        ]:
            body.remove(geom)  # i2rt's stock jaw
        for part, pos, quat, rgba in parts:
            mesh = files[part].stem
            _add_geom(
                body, f"{body.get('name')}_{mesh}", f"{jaws}_{mesh}", pos, quat, rgba
            )
    missing = set(jaw_parts) - found
    if missing:
        raise RuntimeError(
            f"i2rt's linear-4310 model has no {sorted(missing)} body: cannot fit the {gripper} jaws"
        )
    out = tempfile.NamedTemporaryFile(
        prefix=f"raiden_yam_{gripper}_", suffix=".xml", delete=False
    )
    out.close()
    tree.write(out.name)
    return out.name


def get_yam_viz_xml_path(
    side: Optional[str] = None, gripper: Optional[str] = None
) -> str:
    """The robot model the viewers draw (rd teleop/record/replay/serve --visualize, rd visualize): the YAM arm with
    ``gripper`` (None = the one the rig config names, ``raiden._config.gripper()``; Fin-Ray by default). With ``side``
    ("left" or "right"), it also carries that arm's ZED Mini wrist camera and mount, as the stations' arms do."""
    return get_yam_xml_path(gripper, side)
