"""Passive Dynamixel GELLO leaders (``--control gello``): a GELLO arm backdriven by
the operator streams its joints to a YAM follower, single-arm or bimanual.

- :mod:`.driver`: Dynamixel reading (the ``gello`` extra)
- :mod:`.interface`: device configs, the leader adapter, :class:`LeaderStreamGuard`
  and :class:`GelloInterface`
- :mod:`.calibrate`: ``rd calibrate_gello``
"""

from raiden.control.gello.interface import GelloInterface, LeaderStreamGuard

__all__ = ["GelloInterface", "LeaderStreamGuard"]
