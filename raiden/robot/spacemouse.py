"""Open SpaceMice by HID path on Linux (hidraw files) and macOS (hidapi registry paths).

pyspacemouse's ``open_by_path`` insists on a filesystem path, which only exists on
Linux (``/dev/hidrawN``). hidapi on macOS names devices ``DevSrvsID:<n>``; those
are matched against the HID enumeration instead. Both forms are accepted here.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Homebrew's hidapi is not on macOS's default library search path, and SIP
# strips DYLD_* variables from many launchers; point ctypes at it directly.
_MAC_HIDAPI_DIRS = ("/opt/homebrew/lib", "/usr/local/lib")


def _find_hidapi() -> None:
    if sys.platform != "darwin":
        return
    current = os.environ.get("DYLD_FALLBACK_LIBRARY_PATH", "")
    for directory in _MAC_HIDAPI_DIRS:
        if (
            Path(directory) / "libhidapi.dylib"
        ).exists() and directory not in current.split(":"):
            os.environ["DYLD_FALLBACK_LIBRARY_PATH"] = ":".join(
                filter(None, [current, directory])
            )
            return


def list_spacemouse_paths() -> list[tuple[str, str]]:
    """Return ``(path, model)`` for each connected supported SpaceMouse.

    A device that exposes several HID interfaces under one path is listed once.
    """
    _find_hidapi()
    import pyspacemouse
    from easyhid import Enumeration

    models = {
        (spec.vendor_id, spec.product_id): spec.name
        for spec in pyspacemouse.get_device_specs().values()
    }
    seen, found = set(), []
    for device in Enumeration().find():
        model = models.get((device.vendor_id, device.product_id))
        if model is None or device.path in seen:
            continue
        seen.add(device.path)
        found.append((device.path, model))
    return found


def open_spacemouse(path: str, **options):
    """Open one SpaceMouse by hidraw file or hidapi registry path (nonblocking)."""
    _find_hidapi()
    import pyspacemouse

    if Path(path).exists():
        return pyspacemouse.open_by_path(path, **options)
    from easyhid import Enumeration
    from pyspacemouse import api

    for device in Enumeration().find():
        if device.path != str(path):
            continue
        for spec in pyspacemouse.get_device_specs().values():
            if (spec.vendor_id, spec.product_id) == (
                device.vendor_id,
                device.product_id,
            ):
                # pyspacemouse 2.0.0 exposes this only through open()/open_by_path().
                return api._create_and_open_device(
                    spec=spec, hid_device=device, **options
                )
        raise ValueError(f"HID device {path} is not a supported SpaceMouse")
    connected = [found for found, _ in list_spacemouse_paths()]
    raise FileNotFoundError(
        f"No SpaceMouse at {path}; connected: {connected or 'none'}"
    )


def main() -> None:
    """Print the connected SpaceMice as ``path  model`` lines."""
    found = list_spacemouse_paths()
    if not found:
        print("No supported SpaceMouse connected")
    for path, model in found:
        print(f"{path}  {model}")


if __name__ == "__main__":
    main()
