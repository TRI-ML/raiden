"""VR hand controllers for end-effector pose teleop: what a source reports, and how
sources are found.

A VR source reports both hand controllers: each one's pose in the station frame (the
left arm base, the frame calibration_results.json and the recordings use), its grip
and trigger, and its two face buttons. ``quest`` (:mod:`raiden.control.vr.quest`) is built
in and reads a Meta Quest's controllers over USB. Other packages register sources
under the ``raiden.vr_sources`` entry-point group, the way hardware backends register
under ``raiden.hardware``; each entry point names a factory that returns a
``VRSource``. ``python -m raiden.control.vr.source`` lists the sources.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from importlib.metadata import EntryPoint, entry_points

import numpy as np

#: Entry-point group under which packages register VR source factories.
ENTRY_POINT_GROUP = "raiden.vr_sources"


@dataclass(frozen=True)
class HandState:
    """One controller's latest sample.

    Attributes:
        pose:       4×4 controller pose in the station frame (left arm base), or
                    None while the controller is not tracked.
        grip:       Grip held. The arm follows the hand only while it is held.
        trigger:    Trigger pull, 0 (released) to 1 (pulled): opens to closes the
                    gripper while the grip is held.
        primary:    Primary face button (A on the right controller, X on the left).
        secondary:  Secondary face button (B on the right controller, Y on the left).
    """

    pose: np.ndarray | None = None
    grip: bool = False
    trigger: float = 0.0
    primary: bool = False
    secondary: bool = False


class VRSource(ABC):
    """A VR runtime's view of both hand controllers.

    The per-arm control loops and the interface's button polling read a source
    at the same time, so implementations must be thread-safe. ``read`` must
    not block: it returns the latest sample.
    """

    @abstractmethod
    def read(self, side: str) -> HandState | None:
        """Latest sample of the ``"right"`` or ``"left"`` controller.

        None while that controller is not connected, or its data is too old to act on.
        """

    def close(self) -> None:
        """Release the runtime.  Default: no-op."""


class VRSourceUnavailable(RuntimeError):
    """The requested VR source is not installed."""


def available_sources() -> dict[str, EntryPoint]:
    """Installed VR source factories by name, excluding the built-in quest."""
    return {ep.name: ep for ep in entry_points(group=ENTRY_POINT_GROUP)}


def open_vr_source(name: str) -> VRSource:
    """Open the VR source named ``name``: ``quest``, or one registered as ``name``."""
    if name == "quest":
        from .quest import QuestSource

        return QuestSource()
    installed = available_sources()
    entry = installed.get(name)
    if entry is None:
        raise VRSourceUnavailable(
            f"No VR source '{name}' is installed; available: "
            + ", ".join(["quest", *sorted(installed)])
        )
    source = entry.load()()
    if not isinstance(source, VRSource):
        raise TypeError(f"VR source '{name}' does not implement VRSource")
    return source


def main() -> None:
    """Print the VR sources as ``name  module:factory`` lines."""
    print("quest  raiden.control.vr.quest:QuestSource (built in)")
    for name, entry in sorted(available_sources().items()):
        print(f"{name}  {entry.value}")


if __name__ == "__main__":
    main()
