"""``rd identify_tactile``: find out which device is which pad, by pressing them.

Tactile devices look alike on USB, and their serial numbers say nothing about
where a pad is mounted. This command opens every device of the sensor type plugged
in, takes a baseline with nothing touching the pads, then asks the operator to
press each pad in turn. The one device that responds gets that pad's name, and the
names are written to ``~/.config/raiden/tactile.json`` (other settings in the file
are kept). It works with any sensor type in :mod:`raiden.tactile.config`.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import threading
import time
from pathlib import Path
from typing import Dict, Optional, Sequence

from raiden._config import TACTILE_CONFIG
from raiden.tactile.base import TactileError, TactileSensors
from raiden.tactile.config import DEFAULT_TYPE, make_tactile_sensors, sensor_type

#: Default pad names, in the order they are asked for. The first word is the arm,
#: the last the finger, both left or right as seen from behind the arm.
DEFAULT_NAMES = (
    "left_gripper_left",
    "left_gripper_right",
    "right_gripper_left",
    "right_gripper_right",
)
#: Default: a taxel counts as pressed this far above its baseline (counts)...
PRESSED_COUNTS = 400
#: ... and a pad counts as pressed with at least this many pressed taxels.
#: Both are well above noise and drift at rest, and well below a fingertip press.
PRESSED_TAXELS = 10
#: Live frames (15 a second) a press or a release must last.
STEADY_FRAMES = 5
#: Longest wait for a pad to read as released. Velostat relaxes slowly after a
#: firm press, so the baseline is taken again after this anyway.
RELEASE_TIMEOUT_S = 3.0


def pressed_sensors(
    frames: Dict[str, Sequence[int]],
    baselines: Dict[str, Sequence[float]],
    min_counts: int = PRESSED_COUNTS,
    min_taxels: int = PRESSED_TAXELS,
) -> Dict[str, int]:
    """The sensors whose newest frame is pressed, with how many taxels are.

    Args:
        frames: Each sensor's newest frame (counts; -1 = taxel not read).
        baselines: Each sensor's baseline from ``TactileSensors.zero`` (-1 = none).
        min_counts: A taxel is pressed this far above its baseline.
        min_taxels: A sensor is pressed with at least this many pressed taxels.

    Returns:
        ``{name: number of pressed taxels}`` for the pressed sensors only.
    """
    import numpy as np

    out = {}
    for name, frame in frames.items():
        base = baselines.get(name)
        if base is None:
            continue
        v = np.asarray(frame, dtype=np.float64)
        b = np.asarray(base, dtype=np.float64)
        valid = (v >= 0) & (b >= 0)
        n = int(np.sum(valid & (v - b > min_counts)))
        if n >= min_taxels:
            out[name] = n
    return out


def _board_label(port: str, index: int) -> str:
    """A short name for a device while it is unidentified, from its USB serial."""
    m = re.search(r"_([0-9A-Fa-f]{6,})-if\d+$", port)
    return f"board_{m.group(1)}" if m else f"board_{index}"


class _Latest:
    """Each sensor's newest live frame, filled in by the sensors' live callback."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.frames: Dict[str, list] = {}
        self.count = 0

    def __call__(self, msg: dict) -> None:
        with self.lock:
            self.frames = msg.get("sensors") or {}
            self.count += 1

    def next(self, after: int, timeout: float = 2.0) -> "tuple[int, dict]":
        deadline = time.time() + timeout
        while time.time() < deadline:
            with self.lock:
                if self.count > after:
                    return self.count, dict(self.frames)
            time.sleep(0.01)
        raise TactileError("no live frames from the tactile boards")


def _wait_for_press(
    latest: _Latest, baselines: dict, limits: dict
) -> "tuple[str, int]":
    """Block until exactly one board stays pressed; return its temporary name and
    how many of its taxels were pressed."""
    seen, streak, last = 0, 0, None
    hint_at = time.time() + 5.0
    while True:
        seen, frames = latest.next(seen)
        pressed = pressed_sensors(frames, baselines, **limits)
        if not pressed and time.time() > hint_at:
            print("    no press seen yet: press the pad firmly with a fingertip")
            hint_at = time.time() + 5.0
        if len(pressed) > 1:
            print(
                f"    more than one pad reads as pressed ({', '.join(pressed)}); "
                "press only one"
            )
            streak, last = 0, None
            time.sleep(0.5)
            continue
        current = next(iter(pressed), None)
        streak = streak + 1 if current is not None and current == last else 1
        last = current
        if current is not None and streak >= STEADY_FRAMES:
            return current, pressed[current]


def _wait_for_release(
    latest: _Latest, baselines: dict, limits: dict, board: str
) -> None:
    """Wait until ``board`` reads as released, or for RELEASE_TIMEOUT_S."""
    seen, quiet = 0, 0
    deadline = time.time() + RELEASE_TIMEOUT_S
    while quiet < STEADY_FRAMES and time.time() < deadline:
        seen, frames = latest.next(seen)
        pressed = pressed_sensors({board: frames.get(board, [])}, baselines, **limits)
        quiet = 0 if pressed else quiet + 1


def _release_and_rezero(
    sensors: TactileSensors, latest: _Latest, baselines: dict, limits: dict, board: str
) -> dict:
    """Let the operator release ``board``, then take a fresh baseline so slow
    relaxation or drift on any pad does not read as the next press."""
    _wait_for_release(latest, baselines, limits, board)
    time.sleep(0.5)
    return sensors.zero(warn=False)


def _open_viewer(module, sensors: TactileSensors, latest: _Latest):
    """The sensor type's live window, fed alongside ``latest``; None without one."""
    preview = module.open_viewer(sensors, "rd identify_tactile")
    if preview is None:
        return None

    def feed(msg: dict) -> None:
        latest(msg)
        preview.offer_tactile(msg)

    sensors.live_callback = feed
    return preview


def _show(preview, text: str, baselines: Optional[dict] = None) -> None:
    if preview is not None:
        preview.set_status(text, baselines)


def identify_tactile(
    names: Sequence[str] = DEFAULT_NAMES,
    config_file: str = TACTILE_CONFIG,
    min_counts: int = PRESSED_COUNTS,
    min_taxels: int = PRESSED_TAXELS,
    viewer: bool = True,
    kind: Optional[str] = None,
) -> Optional[Dict[str, str]]:
    """Name every device by pressing its pad, and write the names to ``config_file``.

    Args:
        names: Pad names, in the order they are asked for; one per device.
        config_file: The tactile.json to write.
        min_counts: A taxel is pressed this far above its baseline.
        min_taxels: A pad is pressed with at least this many pressed taxels.
        viewer: Show the pads live in a window while identifying them.
        kind: Sensor type; default: tactile.json's ``"type"``, else ``"opentac"``.

    Returns:
        The new ``{name: device}``, or None if nothing was written.
    """
    limits = dict(min_counts=min_counts, min_taxels=min_taxels)
    names = list(names)
    if len(set(names)) != len(names):
        raise TactileError(f"pad names must be unique: {names}")
    config_path = Path(config_file).expanduser()
    old = json.loads(config_path.read_text()) if config_path.exists() else {}
    kind = kind or old.get("type", DEFAULT_TYPE)
    module = sensor_type(kind)

    devices = module.find_devices()
    if len(devices) != len(names):
        raise TactileError(
            f"found {len(devices)} device(s) but {len(names)} pad name(s) "
            f"({', '.join(names)}); pass one name per device with --names"
        )

    # Start every device under a temporary name, with the type's other settings
    # from tactile.json.
    labels = {_board_label(p, i): p for i, p in enumerate(devices)}
    temp_cfg = {k: v for k, v in old.items() if k != "sensors"}
    temp_cfg.update(type=kind, sensors=labels)
    with tempfile.NamedTemporaryFile("w", suffix="_tactile.json", delete=False) as tmp:
        json.dump(temp_cfg, tmp)
    sensors = make_tactile_sensors(temp_cfg, tmp.name)
    latest = _Latest()
    sensors.live_callback = latest
    preview = None
    try:
        sensors.open()
        if viewer:
            preview = _open_viewer(module, sensors, latest)
        _show(preview, "Hands off every pad, then press Enter in the terminal")
        input("\n  Keep hands off every pad, then press Enter to take the baseline...")
        baselines = sensors.zero()
        assigned: Dict[str, str] = {}  # temporary name -> pad name
        for name in names:
            _show(preview, f"Press and hold:  {name}", baselines)
            print(f"\n  Press and hold the pad: {name}")
            while True:
                board, n = _wait_for_press(latest, baselines, limits)
                if board in assigned:
                    print(f"    that pad is already {assigned[board]}; press {name}")
                    baselines = _release_and_rezero(
                        sensors, latest, baselines, limits, board
                    )
                    _show(preview, f"Press and hold:  {name}", baselines)
                    continue
                break
            assigned[board] = name
            if preview is not None:
                preview.label_tactile(board, name)
            print(f"    ✓ {name} = {board} ({n} taxels pressed). Release it.")
            _show(preview, f"✓ {name}. Release it.")
            baselines = _release_and_rezero(sensors, latest, baselines, limits, board)
        _show(preview, "All pads identified - see the terminal", baselines)
    finally:
        if preview is not None:
            preview.close()
        sensors.close()
        os.unlink(tmp.name)

    board_of = {name: board for board, name in assigned.items()}
    named = {name: labels[board_of[name]] for name in names}
    print("\n  Result:")
    for name, port in named.items():
        was = next((n for n, p in old.get("sensors", {}).items() if p == port), None)
        note = "" if was in (None, name) else f"   (was {was})"
        print(f"    {name:24s} {port}{note}")
    if input(f"\n  Write these to {config_path}? [y/N] ").strip().lower() != "y":
        print("  Nothing written.")
        return None
    if config_path.exists():
        backup = config_path.with_name(config_path.name + ".bak")
        backup.write_text(config_path.read_text())
        print(f"  Previous file saved as {backup}")
    config_path.parent.mkdir(parents=True, exist_ok=True)
    new_cfg = {**old, "type": kind, "sensors": named}
    config_path.write_text(json.dumps(new_cfg, indent=2) + "\n")
    print(f"  ✓ Wrote {config_path}")
    return named
