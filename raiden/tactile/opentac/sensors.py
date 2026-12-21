"""OpenTac sensors: the sidecar process that reads the boards, and finding them.

The boards are read by a sidecar process (:mod:`.sidecar`) that runs with the same
Python as raiden and needs the ``opentac`` extra. Keeping it in its own process
keeps four boards at about 200 Hz off the recorder's threads.
:class:`OpenTacSensors` starts it once per session and tells it when each episode
starts and stops.

tactile.json for OpenTac (``"type"`` may be left out)::

    {
      "type": "opentac",
      "sensors": {
        "left_gripper_left":   "/dev/serial/by-id/usb-...-if00",
        "left_gripper_right":  "/dev/serial/by-id/usb-...-if00",
        "right_gripper_left":  "/dev/serial/by-id/usb-...-if00",
        "right_gripper_right": "/dev/serial/by-id/usb-...-if00"
      },
      "hdr": true,
      "mux_settle_us": 8
    }

Each episode then gets ``tactile/<sensor>/`` holding OpenTac's take format
(``tactile.npz``, ``manifest.json``, ``take.json``).
"""

from __future__ import annotations

import importlib.util
import json
import os
import queue
import subprocess
import sys
import threading
from pathlib import Path
from typing import Callable, Dict, List, Optional

from raiden._config import TACTILE_CONFIG
from raiden.tactile.base import TactileError, TactileSensors

_SIDECAR = Path(__file__).resolve().parent / "sidecar.py"


def _require_opentac() -> None:
    """Raise a clear error when the ``opentac`` extra is not installed."""
    if importlib.util.find_spec("opentac") is None:
        raise TactileError(
            "OpenTac is not installed. Install raiden with the opentac extra, "
            'e.g. uv tool install -e ".[zed,opentac]"'
        )


def list_boards() -> int:
    """Print the OpenTac boards plugged in, with their by-id paths; return the
    sidecar's exit code (1 when no board is found)."""
    _require_opentac()
    return subprocess.run([sys.executable, str(_SIDECAR), "--list"]).returncode


def find_boards() -> List[str]:
    """Stable ``/dev/serial/by-id`` paths of the OpenTac boards plugged in."""
    _require_opentac()
    from opentac.device.link import not_found, survey

    by_id = {}
    root = Path("/dev/serial/by-id")
    if root.is_dir():
        for link in root.iterdir():
            by_id[os.path.realpath(link)] = str(link)
    ports = survey()
    boards = [
        by_id.get(os.path.realpath(p), p)
        for p, kind in sorted(ports.items())
        if kind == "board"
    ]
    if not boards:  # says why: no device, permissions, or another program has it
        raise TactileError(str(not_found("board", ports)))
    return boards


class OpenTacSensors(TactileSensors):
    """One sidecar process for the whole recording session."""

    kind = "opentac"

    def __init__(
        self,
        config: dict,
        config_path: str = TACTILE_CONFIG,
        hdr: Optional[bool] = None,
    ):
        super().__init__()
        self.config = config
        self.hdr = hdr  # None: tactile.json's "hdr"; True/False overrides it
        self.config_path = str(Path(config_path).expanduser())
        # Called with {"sensors": {name: {"t": [host_s...], "raw": [[counts...]...]}}}
        # carrying every frame while streaming (see set_streaming), on the reader thread.
        self.frames_callback: Optional[Callable[[dict], None]] = None
        self._proc: Optional[subprocess.Popen] = None
        self._replies: "queue.Queue[dict]" = queue.Queue()

    # -- process plumbing ------------------------------------------------

    def _reader(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        for line in self._proc.stdout:
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                print(f"  [tactile] {line}")
                continue
            if msg.get("event") == "live":
                cb = self.live_callback
                if cb is not None:
                    try:
                        cb(msg)
                    except Exception:
                        pass  # the live view must never stop the reader
                continue
            if msg.get("event") == "frames":
                cb = self.frames_callback
                if cb is not None:
                    try:
                        cb(msg)
                    except Exception as exc:
                        print(f"  [tactile] frames callback failed: {exc}")
                continue
            self._replies.put(msg)
        self._replies.put({"event": "exited"})

    def _send(self, obj: dict) -> None:
        if self._proc is None or self._proc.poll() is not None:
            raise TactileError("tactile sidecar is not running")
        assert self._proc.stdin is not None
        # Every request waits for its reply, so a reply still queued answers one that
        # timed out; left there, it would be read as this request's.
        while True:
            try:
                stale = self._replies.get_nowait()
            except queue.Empty:
                break
            if stale.get("event") == "exited":
                self._replies.put(stale)
                break
        self._proc.stdin.write(json.dumps(obj) + "\n")
        self._proc.stdin.flush()

    def _wait(self, timeout: float) -> dict:
        try:
            msg = self._replies.get(timeout=timeout)
        except queue.Empty:
            raise TactileError(f"tactile sidecar did not answer within {timeout:.0f} s")
        if msg.get("event") == "exited":
            raise TactileError("tactile sidecar exited (see [tactile] lines above)")
        return msg

    # -- session ---------------------------------------------------------

    def open(self) -> None:
        _require_opentac()
        cmd = [sys.executable, str(_SIDECAR), "--config", self.config_path]
        if self.hdr is not None:
            cmd += ["--hdr", "on" if self.hdr else "off"]
        print(
            f"Starting tactile sidecar ({len(self.config['sensors'])} sensor(s)); "
            "keep hands off the pads while the boards measure their zero..."
        )
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
            text=True,
            bufsize=1,
            # Own session: Ctrl-C in the terminal goes to raiden only, which then
            # stops the episode and tells the sidecar to save.
            start_new_session=True,
        )
        threading.Thread(
            target=self._reader, daemon=True, name="tactile-reader"
        ).start()
        msg = self._wait(timeout=30.0)  # opens every board; HDR zeroes each gain
        if msg.get("event") != "ready":
            self.close()
            raise TactileError(msg.get("error", f"unexpected reply {msg}"))
        self.sensors = msg["sensors"]
        self.geometry = msg.get("geometry") or {}
        for name, s in self.sensors.items():
            print(
                f"  ✓ {name}: {s['board']}, skin {s['skin']}, {s['n_taxels']} taxels"
                + (", HDR" if s.get("hdr") else "")
            )

    def start_episode(self, episode_dir: Path) -> dict:
        self._send(
            {"cmd": "start", "dir": str(Path(episode_dir).resolve() / "tactile")}
        )
        msg = self._wait(timeout=10.0)
        if not msg.get("ok"):
            raise TactileError(msg.get("error", "start failed"))
        info = msg.get("baseline") or {}
        if info:
            frames = sorted({i.get("frames", 0) for i in info.values()})
            print(
                f"  ✓ Tactile baseline reset ({len(info)} sensor(s), "
                f"{'/'.join(map(str, frames))} frames each)"
            )
        if msg.get("warning"):
            print(f"\n  WARNING: tactile {msg['warning']} (recording it anyway)\n")
        return msg

    def stop_episode(self) -> dict:
        self._send({"cmd": "stop"})
        msg = self._wait(timeout=60.0)  # saving compresses every frame
        for name, s in msg.get("sensors", {}).items():
            hz = f", {s['hz']} Hz" if s.get("hz") else ""
            print(f"  ✓ Tactile {name}: {s.get('frames', 0)} frames{hz}")
        if msg.get("warning"):
            print(f"  Warning: tactile: {msg['warning']}")
        if not msg.get("ok"):
            print(f"  Warning: tactile: {msg.get('error')}")
        return msg

    def zero(self, warn: bool = True) -> Dict[str, "list"]:
        """Reset every sensor's baseline from its latest frames, as start_episode does,
        without starting a take. Returns {sensor: baseline (n_taxels,), -1 = none}.

        Args:
            warn: Print the sidecar's warnings (e.g. a pad that looks pressed).
        """
        self._send({"cmd": "zero"})
        msg = self._wait(timeout=10.0)
        if warn and msg.get("warning"):
            print(f"\n  WARNING: tactile {msg['warning']}\n")
        if not msg.get("ok"):
            raise TactileError(msg.get("error", "zero failed"))
        return msg["baselines"]

    def set_streaming(self, on: bool) -> None:
        """Send every frame to frames_callback (on) or stop (off)."""
        self._send({"cmd": "stream", "on": bool(on)})
        msg = self._wait(timeout=10.0)
        if not msg.get("ok"):
            raise TactileError(msg.get("error", "stream command failed"))

    def close(self) -> None:
        if self._proc is None:
            return
        if self._proc.poll() is None:
            try:
                self._send({"cmd": "quit"})
                self._proc.wait(timeout=10.0)
            except Exception:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
        self._proc = None
