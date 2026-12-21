#!/usr/bin/env python3
"""Render the docs' gripper figures from Raiden's own robot models.

Writes, into OUT_DIR (docs/assets for the docs):

* ``gripper_finray.webp`` / ``gripper_linear_4310.webp``: the YAM's gripper with each of the two jaw sets
  (``raiden.robot_models.GRIPPERS``), the same arm pose and view;
* ``robot_overlay_boards.webp``: both arms with their wrist cameras on their v3 base boards, the model the live
  viewers' contour overlay draws (``raiden.viz_utils.BimanualContourRenderer``).

Offscreen MuJoCo, so it needs an OpenGL context: on a Linux box with a GPU, ``MUJOCO_GL=egl`` (the default here), or
``MUJOCO_GL=osmesa`` without one. Writing WebP needs Pillow::

    MUJOCO_GL=egl python scripts/render_gripper_figures.py docs/assets
    MUJOCO_GL=egl python scripts/render_gripper_figures.py docs/assets --background 1c1d22 --suffix _dark   # dark theme
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import cv2  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

# The docs' figure card: light by default, --background for the dark theme's card.
BACKGROUND = np.array([242, 241, 237], dtype=np.float32)
SUFFIX = ""
SUPERSAMPLE = 3

ARM = (0.33, 0.34, 0.37, 1)
HOUSING = (0.20, 0.20, 0.22, 1)
JAWS = (0.86, 0.10, 0.22, 1)  # the part that differs between the grippers: Raiden red
ADAPTER = (0.10, 0.10, 0.11, 1)
CAMERA = (0.07, 0.07, 0.08, 1)
BOARD = (0.78, 0.78, 0.75, 1)


def _color(name: str, body: str) -> tuple:
    """Figure colours by part (geom and body names of raiden's YAM models)."""
    if "wristcam" in name:
        return CAMERA
    if "board" in name:
        return BOARD
    if "adapter" in name or "carriage" in name:
        return ADAPTER
    if body.endswith(("tip_left", "tip_right")):
        return JAWS
    if body.endswith("link_6"):
        return HOUSING
    return ARM


def _recolor(model: mujoco.MjModel) -> None:
    for g in range(model.ngeom):
        body = model.body(model.geom_bodyid[g]).name or ""
        model.geom_rgba[g] = _color(model.geom(g).name or "", body)
        model.geom_matid[g] = -1


def _light(model: mujoco.MjModel) -> None:
    model.vis.headlight.ambient[:] = 0.42
    model.vis.headlight.diffuse[:] = 0.62
    model.vis.headlight.specular[:] = 0.08


def _render(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    camera: mujoco.MjvCamera,
    size: tuple,
    option: mujoco.MjvOption | None = None,
) -> np.ndarray:
    """(RGB on BACKGROUND, drawn mask), supersampled: the segmentation gives the silhouette, so edges blend into the
    card."""
    width, height = size
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, width * SUPERSAMPLE)
    model.vis.global_.offheight = max(model.vis.global_.offheight, height * SUPERSAMPLE)
    option = option or mujoco.MjvOption()
    option.sitegroup[:] = 0  # no site markers
    renderer = mujoco.Renderer(
        model, height=height * SUPERSAMPLE, width=width * SUPERSAMPLE
    )
    try:
        renderer.update_scene(data, camera=camera, scene_option=option)
        rgb = renderer.render().astype(np.float32)
        renderer.enable_segmentation_rendering()
        renderer.update_scene(data, camera=camera, scene_option=option)
        seg = renderer.render()[..., 0]
    finally:
        renderer.close()
    alpha = (seg >= 0).astype(np.float32)[..., None]
    out = rgb * alpha + BACKGROUND * (1 - alpha)
    out = cv2.resize(out, (width, height), interpolation=cv2.INTER_AREA)
    mask = cv2.resize(alpha[..., 0], (width, height), interpolation=cv2.INTER_AREA)
    return np.clip(out + 0.5, 0, 255).astype(np.uint8), mask > 0.01


def _crop(images, masks, margin: float = 0.05):
    """Crop the images alike, to what any of them drew, with a margin of the larger side."""
    ys, xs = np.nonzero(np.logical_or.reduce(masks))
    shape = images[0].shape
    pad = int(margin * max(shape[:2]))
    y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad + 1, shape[0])
    x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad + 1, shape[1])
    return [image[y0:y1, x0:x1] for image in images]


def _free_camera(lookat, distance, azimuth, elevation) -> mujoco.MjvCamera:
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = lookat
    camera.distance = distance
    camera.azimuth = azimuth
    camera.elevation = elevation
    return camera


def _save(image: np.ndarray, path: Path, quality: int = 88) -> None:
    Image.fromarray(image).save(path, "WEBP", quality=quality, method=6)
    print(
        f"  {path} ({path.stat().st_size / 1024:.0f} KB, {image.shape[1]}x{image.shape[0]})"
    )


# The gripper pointing down in front of the base, half open, the jaws opening across the view.
ARM_POSE = np.array([0.0, 1.0, 1.0, -1.0, 0.0, 0.0])
GRIPPER_OPEN = 0.55  # of the stroke


def _drive(model: mujoco.MjModel, data: mujoco.MjData, q6, opening, prefix="") -> None:
    arm = [model.joint(f"{prefix}joint{k}").id for k in range(1, 7)]
    for j, q in zip(arm, q6):
        data.qpos[model.jnt_qposadr[j]] = q
    for j in range(model.njnt):
        if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_SLIDE and model.joint(
            j
        ).name.startswith(prefix):
            lo, hi = model.jnt_range[j]
            data.qpos[model.jnt_qposadr[j]] = lo + opening * (hi - lo)
    mujoco.mj_forward(model, data)


def render_grippers(out_dir: Path, size=(1100, 1100)) -> None:
    from raiden import _xml_paths as xp
    from raiden import robot_models

    names, images, masks = list(robot_models.GRIPPERS), [], []
    for gripper in names:
        model = mujoco.MjModel.from_xml_path(xp.get_yam_xml_path(gripper))
        data = mujoco.MjData(model)
        _drive(model, data, ARM_POSE, GRIPPER_OPEN)
        _recolor(model)
        _light(model)
        grasp = data.site_xpos[model.site("grasp_site").id]
        flange = data.site_xpos[model.site("tcp_site").id]
        camera = _free_camera(0.6 * grasp + 0.4 * flange, 0.6, 200, -20)
        image, mask = _render(model, data, camera, size)
        images.append(image)
        masks.append(mask)
    for gripper, image in zip(names, _crop(images, masks)):  # framed alike
        _save(image, out_dir / f"gripper_{gripper}{SUFFIX}.webp")


def render_overlay(out_dir: Path, size=(1400, 1000)) -> None:
    from raiden.viz_utils import BimanualContourRenderer

    T_right_in_left = np.eye(4)
    T_right_in_left[1, 3] = -0.5915  # the overlay's default spacing (uncalibrated)
    scene = BimanualContourRenderer(T_right_in_left, width=320, gripper="finray")
    model = scene._model
    data = mujoco.MjData(model)
    for prefix, q6 in (  # both reaching forward and in, over the table
        ("L_", np.array([-0.35, 1.4, 1.0, -0.7, 0.0, 0.0])),
        ("R_", np.array([0.35, 1.4, 1.0, -0.7, 0.0, 0.0])),
    ):
        _drive(model, data, q6, 0.7, prefix)
    _recolor(model)
    _light(model)
    option = mujoco.MjvOption()
    for group in scene._wrist_group.values():
        option.geomgroup[group] = 1
    camera = _free_camera([0.22, -0.2958, 0.12], 1.2, 205, -28)
    image, mask = _render(model, data, camera, size, option)
    _save(_crop([image], [mask])[0], out_dir / f"robot_overlay_boards{SUFFIX}.webp")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("out_dir", type=Path, help="where to write the .webp figures")
    parser.add_argument(
        "--background",
        default=None,
        help="card colour as RRGGBB (default the light card f2f1ed)",
    )
    parser.add_argument(
        "--suffix", default="", help="appended to the file names, e.g. _dark"
    )
    args = parser.parse_args()
    global SUFFIX
    SUFFIX = args.suffix
    if args.background:
        BACKGROUND[:] = [int(args.background[i : i + 2], 16) for i in (0, 2, 4)]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    render_grippers(args.out_dir)
    render_overlay(args.out_dir)


if __name__ == "__main__":
    main()
