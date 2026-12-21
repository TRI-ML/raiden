"""Discover, select and hold the process-wide hardware backend."""

from __future__ import annotations

import atexit
import os
import sys
import threading
from collections.abc import Mapping
from importlib.metadata import EntryPoint, entry_points
from typing import Any

from .backend import HardwareBackend, StationBackend

#: Entry-point group under which packages register backend factories. Each
#: factory is called with the ``--<name>-*`` options as a mapping of strings.
ENTRY_POINT_GROUP = "raiden.hardware"

_INSTALL_HINTS = {"sim": "pip install raiden-sim"}
_lock = threading.Lock()
_active: HardwareBackend | None = None


class BackendUnavailable(RuntimeError):
    """The requested hardware backend is not installed."""


def available_backends() -> dict[str, EntryPoint]:
    """Installed backend factories by name, excluding the built-in station."""
    return {ep.name: ep for ep in entry_points(group=ENTRY_POINT_GROUP)}


def load_backend(
    name: str, options: Mapping[str, Any] | None = None
) -> HardwareBackend:
    """Create the backend registered as ``name`` with its options."""
    options = dict(options or {})
    if name == "station":
        if options:
            raise ValueError("The station backend takes no options")
        return StationBackend()
    entry = available_backends().get(name)
    if entry is None:
        hint = _INSTALL_HINTS.get(name)
        raise BackendUnavailable(
            f"No '{name}' hardware backend is installed"
            + (f"; install it with: {hint}" if hint else "")
        )
    backend = entry.load()(options)
    if not isinstance(backend, HardwareBackend):
        raise TypeError(f"Backend '{name}' does not implement HardwareBackend")
    return backend


def activate(backend: HardwareBackend) -> HardwareBackend:
    """Make ``backend`` the process-wide hardware source.

    Must run before station modules are imported when the backend redirects
    the configuration directory or sets a data namespace, because
    ``raiden._config`` reads both once, at import. ``rd`` does this from its
    entry point.

    Raises:
        RuntimeError: ``raiden._config`` was already imported with another
            configuration directory, or without the backend's data namespace
            (its S3 stages would put the backend's recordings elsewhere, the
            physical stations' ``raw/`` when no namespace was set). Nothing is
            changed in that case.
    """
    global _active
    with _lock:
        if _active is not None and _active is not backend:
            raise RuntimeError(f"Hardware backend '{_active.name}' is already active")
        config_dir = backend.config_dir()
        namespace = backend.data_namespace
        loaded = sys.modules.get("raiden._config")
        if loaded is not None:
            if config_dir is not None and os.environ.get("RAIDEN_CONFIG_DIR") != str(
                config_dir
            ):
                raise RuntimeError(
                    "Activate the hardware backend before importing raiden modules"
                )
            if namespace and loaded.S3_RAW_STAGE != _raw_stage(namespace):
                raise RuntimeError(
                    "Activate the hardware backend before importing raiden modules: "
                    f"raiden._config was imported with S3 raw stage "
                    f"'{loaded.S3_RAW_STAGE}', so '{backend.name}' recordings would "
                    f"upload there instead of '{_raw_stage(namespace)}'. A backend that "
                    "imports raiden while it is built must set "
                    f"RAIDEN_DATA_NAMESPACE={namespace.strip('/')} first"
                )
        if config_dir is not None:
            os.environ["RAIDEN_CONFIG_DIR"] = str(config_dir)
        if namespace:
            os.environ["RAIDEN_DATA_NAMESPACE"] = namespace
        _active = backend
    atexit.register(backend.close)
    return backend


def _raw_stage(namespace: str) -> str:
    """``raiden._config.S3_RAW_STAGE`` under ``RAIDEN_DATA_NAMESPACE=namespace``."""
    namespace = namespace.strip("/")
    return f"{namespace}/raw" if namespace else "raw"


def active() -> HardwareBackend:
    """The active backend; a physical station unless another was activated."""
    global _active
    with _lock:
        if _active is None:
            _active = StationBackend()
        return _active


def deactivate() -> None:
    """Close and forget the active backend (tests and embedding only)."""
    global _active
    with _lock:
        backend, _active = _active, None
    if backend is not None:
        backend.close()
