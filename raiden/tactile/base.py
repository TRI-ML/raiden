"""The interface every tactile sensor type implements, and helpers shared by all.

``rd record`` and ``rd identify_tactile`` only use :class:`TactileSensors`; each
sensor type (``raiden.tactile.<type>``) provides one implementation. See
:mod:`raiden.tactile.config` for how a type is chosen and registered.

A recorded episode keeps each type's own files under ``<episode>/tactile/``. For
``rd convert``, a type loads them into *takes*, one per sensor::

    {
        "t_ns":   (N,) int64     frame times on the reference camera's clock
        "raw":    (N, n_taxels)  readings as the sensor gave them
        "zeroed": (N, n_taxels)  readings minus the episode's baseline, or absent
        "shear":  (N, n, 2)      shear vectors, or absent
    }

which :func:`raiden.tactile.convert.align_tactile` puts on the camera frames.
"""

from __future__ import annotations

import statistics
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Callable, Dict, Optional


class TactileError(RuntimeError):
    """A tactile sensor could not be configured, started or read."""


def measure_clock_offset_ns(camera_clock: Callable[[], int], samples: int = 21) -> int:
    """Median of (camera clock - host unix clock), each pair read back to back."""
    diffs = []
    for _ in range(samples):
        a = time.time_ns()
        c = camera_clock()
        b = time.time_ns()
        diffs.append(c - (a + b) // 2)
    return int(statistics.median(diffs))


class TactileSensors(ABC):
    """All the tactile sensors of one station, open for a whole recording session.

    Frames are stamped with the host's unix clock; the recorder measures the
    offset to the reference camera at each episode's start and stop.
    """

    #: Sensor type, as in tactile.json's ``"type"``; stored with every recording.
    kind: str = "base"

    def __init__(self) -> None:
        #: {sensor name: description}, filled in by :meth:`open`.
        self.sensors: Dict[str, dict] = {}
        #: {sensor name: layout for live views}, filled in by :meth:`open`.
        self.geometry: Dict[str, object] = {}
        #: Called with ``{"t": host_s, "sensors": {name: [readings...]}}`` about
        #: 15 times a second while open. Must be quick and must not raise.
        self.live_callback: Optional[Callable[[dict], None]] = None

    @abstractmethod
    def open(self) -> None:
        """Start reading every sensor; raise :class:`TactileError` on failure."""

    @abstractmethod
    def start_episode(self, episode_dir: Path) -> dict:
        """Take each sensor's baseline and start saving frames for an episode.

        Returns a reply with at least ``ok``; also ``t_start`` (host s),
        ``baseline`` ({sensor: summary}) and ``warning`` when there is one.
        """

    @abstractmethod
    def stop_episode(self) -> dict:
        """Stop saving and write the episode's files under ``episode_dir/tactile``.

        Returns a reply with ``ok``, ``t_stop`` (host s), ``sensors`` ({sensor:
        {"frames": n, "hz": rate}}), and ``warning`` or ``error`` when there is one.
        """

    @abstractmethod
    def zero(self, warn: bool = True) -> Dict[str, list]:
        """Take a fresh baseline without starting an episode.

        Returns {sensor: baseline per taxel}, -1 where a taxel has none.
        """

    @abstractmethod
    def close(self) -> None:
        """Stop reading; safe to call more than once."""
