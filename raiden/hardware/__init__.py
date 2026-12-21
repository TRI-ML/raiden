"""Where Raiden's arms and cameras come from.

Station code never constructs hardware directly. It asks the active
:class:`HardwareBackend` for each arm and camera, so the same controller,
teleoperation, recorder, policy server and converter run unchanged against
real hardware or a simulator.

The default :class:`StationBackend` talks to a physical station: YAM arms over
CAN through i2rt and ZED/RealSense cameras. Other backends are separate
packages that register a factory under the ``raiden.hardware`` entry-point
group; ``rd --sim ...`` selects the one named ``sim`` (``pip install
raiden-sim``). See ``docs/guide/simulation.md``.
"""

from .backend import ARM_METHODS, HardwareBackend, StationBackend
from .registry import (
    ENTRY_POINT_GROUP,
    BackendUnavailable,
    activate,
    active,
    available_backends,
    deactivate,
    load_backend,
)

__all__ = [
    "ARM_METHODS",
    "ENTRY_POINT_GROUP",
    "BackendUnavailable",
    "HardwareBackend",
    "StationBackend",
    "activate",
    "active",
    "available_backends",
    "deactivate",
    "load_backend",
]
