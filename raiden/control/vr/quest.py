"""Meta Quest controllers over USB, as the ``quest`` VR source.

The Quest only tracks the controllers: ``oculus_reader`` installs a small app on
the headset over adb, which streams both controllers' poses and buttons to this
computer, and the operator watches the robot. The app sends the poses relative to
the headset, so the headset stays still and is not worn: it sits on the desk in
front of the operator, its cameras facing their hands, like someone across the
table (:data:`FACING_OPERATOR`). VR teleop follows the hand's motion since the grip
closed, so only the headset's orientation matters, not where it sits. Hold a grip
to move that arm.

Opening the source wakes the headset, which then stays awake off-head; closing
it, or the process exiting, lets the headset sleep again. The arms hold, and the
source says why, whenever the hands cannot be followed:

- nothing has arrived :data:`STARTUP_S` after opening (the headset is asleep, or a
  prompt or menu is in front of the app);
- the stream stopped for :data:`STALE_S` (the cable came out, the headset slept);
  ``oculus_reader`` does not reconnect, so after a replug, start the command again;
- the controllers are not tracked, which the app reports as both controllers at
  one pose (usually a prompt or menu in front of the app, often after
  the headset was put on). The buttons still work.

``python -m raiden.control.vr.quest`` prints where the hands are, without a robot.
"""

from __future__ import annotations

import atexit
import threading
import time
from typing import TYPE_CHECKING

import numpy as np

from raiden.control.vr.source import HandState, VRSource, VRSourceUnavailable

if TYPE_CHECKING:
    from oculus_reader.reader import OculusReader

#: A sample older than this (s) is not acted on: the stream stopped.
STALE_S = 0.25
#: Without a first sample this long (s) after opening, the source says so.
STARTUP_S = 5.0
#: The source only reports a status (s) once it has lasted this long, so a
#: flicker of tracking or a short gap in the stream is not news; the arms hold
#: at once either way.
SETTLE_S = 0.5
#: Untracked controllers both read one pose, to within about 0.1 mm; two held
#: controllers are never this close (m, and per rotation-matrix entry).
UNTRACKED_TOL = 1e-3
#: Station axes from the headset's, for a headset facing the operator: its +z
#: points toward the robot's front, its +x (its right) to the operator's left.
FACING_OPERATOR = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])

# adb shell commands: wake the headset and start oculus_reader's app; the headset
# acts as if worn, then sleeps as usual again.
_WAKE = "input keyevent KEYCODE_WAKEUP"
_START_APP = (
    'am start -n "com.rail.oculus.teleop/com.rail.oculus.teleop.MainActivity" '
    "-a android.intent.action.MAIN -c android.intent.category.LAUNCHER"
)
_KEEP_AWAKE = "am broadcast -a com.oculus.vrpowermanager.prox_close"
_RESTORE_SLEEP = "am broadcast -a com.oculus.vrpowermanager.automation_disable"

# What the source says when the hands cannot be followed, by status.
_TROUBLE = {
    "silent": "nothing from the headset yet, so the arms hold. Wake it, and close "
    "any prompt or menu in front of the teleop app",
    "stopped": f"nothing from the headset for {STALE_S} s, so the arms hold. If it "
    "slept, wake it; if the cable came out, plug it back in and start again",
    "untracked": "the controllers are not tracked, so the arms hold. Put the "
    "headset on, close any prompt or menu in front of the teleop app, and set it "
    "back down",
}

# oculus_reader's names per hand.
_KEYS = {
    "right": dict(pose="r", grip="RG", trigger="rightTrig", primary="A", secondary="B"),
    "left": dict(pose="l", grip="LG", trigger="leftTrig", primary="X", secondary="Y"),
}


class QuestSource(VRSource):
    """A Meta Quest's controllers, streamed over USB by ``oculus_reader``.

    Args:
        reader: An ``OculusReader`` already streaming (tests).
    """

    def __init__(self, reader: OculusReader | None = None):
        streaming = reader is not None
        if reader is None:
            reader = _connect()
        self._reader = reader
        self._lock = threading.Lock()
        # The reader's last sample, as it handed it over; to start with, the empty
        # one it holds until the first frame, which is not data.
        self._sample = reader.get_transformations_and_buttons()[0]
        self._transforms: dict = {}
        self._buttons: dict = {}
        self._arrived = 0.0
        self._tracked = True
        self._status, self._since = "waiting", 0.0  # the latest status, and since
        self._said = "waiting"  # the status last reported
        self._closed = False
        self._station_from_headset = np.eye(4)
        self._station_from_headset[:3, :3] = FACING_OPERATOR
        self._shell(_WAKE, "wake the headset")
        self._shell(_KEEP_AWAKE, "keep the headset awake; it may sleep off-head")
        atexit.register(self.close)  # an exit that skips close()
        if not streaming:
            _start_stream(reader)
        self._opened = time.monotonic()
        print("  Quest: on the desk, facing your hands; hold a grip to move that arm")

    def read(self, side: str) -> HandState | None:
        keys = _KEYS[side]
        with self._lock:
            self._update()
            status = self._current_status()
            self._report(status)
            if status not in ("tracked", "untracked"):
                return None
            transforms, buttons = self._transforms, self._buttons
        if keys["grip"] not in buttons or keys["pose"] not in transforms:
            return None  # that controller is off or not tracked
        trigger = float(buttons.get(keys["trigger"], (np.nan,))[0])
        if not np.isfinite(trigger):
            return None
        pose = None  # untracked: the arm holds, the buttons still work
        if status == "tracked":
            pose = self._station_from_headset @ np.asarray(
                transforms[keys["pose"]], dtype=float
            )
        return HandState(
            pose=pose,
            grip=bool(buttons[keys["grip"]]),
            trigger=float(np.clip(trigger, 0.0, 1.0)),
            primary=bool(buttons.get(keys["primary"], False)),
            secondary=bool(buttons.get(keys["secondary"], False)),
        )

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        atexit.unregister(self.close)
        self._shell(
            _RESTORE_SLEEP,
            f"let the headset sleep again; run `adb shell {_RESTORE_SLEEP}`",
        )
        self._reader.running = False  # its logcat thread ends on the next line
        thread = getattr(self._reader, "thread", None)
        if thread is not None:
            thread.join(timeout=1.0)

    def _shell(self, command: str, failure: str) -> None:
        """Run an adb shell command on the headset; a failure is only reported."""
        try:
            self._reader.device.shell(command)
        except Exception as error:  # noqa: BLE001 - teleop works either way
            print(f"  Quest: could not {failure} ({error!r})")

    def _update(self) -> None:
        """Take the reader's latest sample (under the lock)."""
        transforms, buttons = self._reader.get_transformations_and_buttons()
        if transforms is self._sample:
            return  # oculus_reader replaces the sample with each frame it receives
        self._sample = transforms
        self._transforms, self._buttons = transforms or {}, buttons or {}
        self._arrived = time.monotonic()
        right, left = self._transforms.get("r"), self._transforms.get("l")
        self._tracked = (
            right is None
            or left is None
            or not np.allclose(right, left, rtol=0.0, atol=UNTRACKED_TOL)
        )

    def _current_status(self) -> str:
        """``waiting``, ``silent``, ``stopped``, ``untracked`` or ``tracked``."""
        now = time.monotonic()
        if not self._arrived:
            return "waiting" if now - self._opened < STARTUP_S else "silent"
        if now - self._arrived > STALE_S:
            return "stopped"
        return "tracked" if self._tracked else "untracked"

    def _report(self, status: str) -> None:
        """Say when the hands can no longer be followed, and again once they can,
        each once it has lasted :data:`SETTLE_S` (under the lock)."""
        now = time.monotonic()
        if status != self._status:
            self._status, self._since = status, now
        if status == self._said or now - self._since < SETTLE_S:
            return
        previous, self._said = self._said, status
        if status != "tracked":
            print(f"  Quest: {_TROUBLE[status]}", flush=True)
        elif previous != "waiting":
            print("  ✓ Quest: streaming, controllers tracked", flush=True)


def _connect() -> OculusReader:
    """Reach the headset over adb and install oculus_reader's app on it."""
    try:
        from oculus_reader.reader import OculusReader
    except ImportError:
        raise VRSourceUnavailable(
            "The quest VR source needs oculus_reader: install raiden[quest]"
        ) from None
    try:
        return OculusReader(run=False)
    except SystemExit:  # oculus_reader exits when adb cannot reach the headset
        raise VRSourceUnavailable(
            "No Meta Quest over adb: connect it by USB with developer mode on, allow "
            "USB debugging in the headset, and check `adb devices` lists it"
        ) from None


def _start_stream(reader: OculusReader) -> None:
    """``OculusReader.run()``, with the stream on a daemon thread.

    oculus_reader's own thread is not a daemon, so an exit that skips ``close()``
    would wait on it forever.
    """
    reader.running = True
    reader.device.shell(_START_APP)
    reader.thread = threading.Thread(
        target=reader.device.shell,
        args=("logcat -T 0", reader.read_logcat_by_line),
        name="quest-stream",
        daemon=True,
    )
    reader.thread.start()


def main() -> None:
    """Print both hands' positions (station axes) until Ctrl+C."""
    source = QuestSource()
    try:
        while True:
            time.sleep(0.2)
            line = []
            for side in _KEYS:
                hand = source.read(side)
                if hand is None or hand.pose is None:
                    line.append(f"{side}: -")
                else:
                    x, y, z = hand.pose[:3, 3]
                    grip = " grip" if hand.grip else ""
                    line.append(f"{side}: x={x:+.2f} y={y:+.2f} z={z:+.2f}{grip}")
            print("  " + "   ".join(line), flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        source.close()


if __name__ == "__main__":
    main()
