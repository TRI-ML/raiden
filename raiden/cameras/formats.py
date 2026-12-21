"""Recorded camera formats contributed by plugins.

Built-in formats are ZED ``.svo2`` and RealSense ``.bag``. A package can add a
format by registering, under the ``raiden.camera_formats`` entry-point group, a
callable named after the file extension (without the dot)::

    [project.entry-points."raiden.camera_formats"]
    simcam = "raiden_sim.camera:open_recording"

The callable receives ``(camera_name, path)`` and returns a
:class:`~raiden.cameras.base.Camera` in playback mode: ``grab()`` advances to
the next recorded frame and returns ``False`` at the end, ``get_frame()``
returns it with a wall-clock ``timestamp_ns``, and ``get_camera_info()``
returns ``{"fx", "fy", "cx", "cy", "width", "height"}`` for the recorded images.
"""

from __future__ import annotations

from collections.abc import Callable
from importlib.metadata import entry_points
from pathlib import Path

from .base import Camera

ENTRY_POINT_GROUP = "raiden.camera_formats"
_BUILT_IN = {"svo2", "bag"}


def playback_formats() -> dict[str, Callable[[str, Path], Camera]]:
    """Installed plugin formats by file extension."""
    formats = {}
    for entry in entry_points(group=ENTRY_POINT_GROUP):
        if entry.name in _BUILT_IN:
            raise ValueError(f"Plugin cannot replace the built-in .{entry.name} format")
        formats[entry.name] = entry.load()
    return formats
