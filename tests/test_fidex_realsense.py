"""fidex's RealSense wrist-camera support: camera.json lookup, the grab dispatch and the undistortion that lets the
pinhole-only solvers use a RealSense's frames."""

import json

import cv2
import numpy as np

from raiden.calibration import fidex as F

K = np.array([[650.0, 0.0, 640.0], [0.0, 650.0, 360.0], [0.0, 0.0, 1.0]])
DIST = np.array([-0.05, 0.05, 0.0007, 0.0001, -0.016])  # a D405's order of magnitude


def _dot_image(px, size=(1280, 720)):
    img = np.zeros((size[1], size[0], 3), np.uint8)
    cv2.circle(img, (int(round(px[0])), int(round(px[1]))), 6, (255, 255, 255), -1)
    return img


def _centroid(img):
    m = cv2.moments(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    return np.array([m["m10"] / m["m00"], m["m01"] / m["m00"]])


def test_camera_from_config_keeps_type_and_string_serial(tmp_path):
    cfg = tmp_path / "camera.json"
    cfg.write_text(
        json.dumps(
            {
                "scene_camera": {"serial": 31679263, "role": "scene"},
                "left_wrist_camera": {
                    "serial": "261922274249",
                    "type": "realsense",
                    "role": "left_wrist",
                },
            }
        )
    )
    assert F._camera_from_config(str(cfg), "scene_camera") == ("zed", "31679263")
    assert F._camera_from_config(str(cfg), "left_wrist_camera") == (
        "realsense",
        "261922274249",
    )


def test_undistort_moves_points_to_the_pinhole_projection():
    # a point near the corner, where distortion is largest
    X = np.array([[0.30, 0.17, 0.5]])
    distorted = cv2.projectPoints(X, np.zeros(3), np.zeros(3), K, DIST)[0].reshape(2)
    pinhole = cv2.projectPoints(X, np.zeros(3), np.zeros(3), K, None)[0].reshape(2)
    assert np.linalg.norm(distorted - pinhole) > 5  # the case is worth testing

    cams = {"wrist_l": {"name": "left_wrist_camera", "K": K, "dist": DIST.copy()}}
    caps = {"right": [], "left": [(np.zeros(7), [_dot_image(distorted)])]}
    F._undistort_captures(cams, {}, caps)

    assert np.linalg.norm(_centroid(caps["left"][0][1][0]) - pinhole) < 1.0
    assert not np.any(cams["wrist_l"]["dist"])
    np.testing.assert_allclose(cams["wrist_l"]["dist_raw"], DIST)


def test_undistort_leaves_rectified_cameras_alone():
    frame = _dot_image((900, 500))
    cams = {
        "scene": {"name": "scene_camera", "K": K, "dist": np.zeros(5)},
        "wrist_l": {"name": "left_wrist_camera", "K": K, "dist": np.zeros(5)},
    }
    scene = {"scene": [frame]}
    caps = {"right": [], "left": [(np.zeros(7), [frame])]}
    F._undistort_captures(cams, scene, caps)
    assert scene["scene"][0] is frame and caps["left"][0][1][0] is frame
    assert "dist_raw" not in cams["scene"] and "dist_raw" not in cams["wrist_l"]


class _FakeRealSense:
    def __init__(self, ok):
        self.ok, self.buf = ok, np.full((4, 4, 3), 7, np.uint8)

    def grab(self):
        return self.ok

    def get_frame(self):
        return type("Frame", (), {"color": self.buf})()


def test_grab_bgr_realsense_copies_and_reports_failure():
    cam = _FakeRealSense(ok=True)
    img = F._grab_bgr(cam)
    assert img.shape == (4, 4, 3) and img is not cam.buf
    cam.buf[:] = 0  # the SDK reuses its buffer; the grabbed frame must not change
    assert int(img.max()) == 7
    assert F._grab_bgr(_FakeRealSense(ok=False)) is None
