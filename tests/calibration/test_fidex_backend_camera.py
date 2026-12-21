"""fidex opens a camera the hardware backend provides (raiden-sim's) through the Camera interface."""

from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

fidex = pytest.importorskip("raiden.calibration.fidex")

K = np.array([[600.0, 0, 640], [0, 600.0, 360], [0, 0, 1]])


class _Camera:
    def __init__(self, frames_before_ready=2):
        self.opened = self.closed = False
        self._wait = frames_before_ready

    def open(self, enable_depth=False):
        self.opened = True

    def grab(self):
        self._wait -= 1
        return self._wait < 0

    def get_frame(self):
        return SimpleNamespace(color=np.full((720, 1280, 3), 5, np.uint8))

    def get_intrinsics(self):
        return K, np.zeros(5), (1280, 720)

    def close(self):
        self.closed = True


def test_backend_camera_is_opened_with_its_own_intrinsics():
    cam = _Camera()
    backend = SimpleNamespace(make_camera=mock.Mock(return_value=cam))
    with mock.patch("raiden.hardware.active", return_value=backend):
        got, k, dist, w, h = fidex._open_backend_camera(
            "ego_camera", "sim", "sim:ego_camera"
        )
    backend.make_camera.assert_called_once_with(
        name="ego_camera", camera_type="sim", serial="sim:ego_camera", fps=30
    )
    assert got is cam and cam.opened
    np.testing.assert_allclose(k, K)
    assert (w, h) == (1280, 720) and not np.any(dist)
    assert fidex._grab_bgr(cam).shape == (720, 1280, 3)


def test_a_camera_without_frames_is_closed_and_reported():
    cam = _Camera(frames_before_ready=10**9)
    backend = SimpleNamespace(make_camera=mock.Mock(return_value=cam))
    with (
        mock.patch("raiden.hardware.active", return_value=backend),
        mock.patch.object(fidex.time, "time", side_effect=[0.0, 10.0]),
    ):
        with pytest.raises(RuntimeError, match="no frames"):
            fidex._open_backend_camera("scene_camera", "sim", "sim:scene_camera")
    assert cam.closed
