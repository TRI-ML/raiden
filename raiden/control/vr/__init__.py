"""VR hand controllers (``--control vr``): a Meta Quest over USB, or any source
registered under the ``raiden.vr_sources`` entry-point group.

- :mod:`.source`: what a source reports (:class:`HandState`) and how sources are found
- :mod:`.quest`: the built-in Meta Quest source (the ``vr`` extra)
- :mod:`.teleop`: the per-arm control loops (clutched pose following, J-PARSE IK)
- :mod:`.interface`: :class:`VRInterface`, the controller the recorder and teleop use
"""

from raiden.control.vr.interface import VRInterface
from raiden.control.vr.source import (
    HandState,
    VRSource,
    VRSourceUnavailable,
    available_sources,
    open_vr_source,
)
from raiden.control.vr.teleop import VRTeleop, vr_to_target_pose

__all__ = [
    "HandState",
    "VRInterface",
    "VRSource",
    "VRSourceUnavailable",
    "VRTeleop",
    "available_sources",
    "open_vr_source",
    "vr_to_target_pose",
]
