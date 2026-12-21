"""The viewer draws the ZED Mini wrist camera and mount only on arms whose wrist camera is a ZED."""

import json

from raiden._xml_paths import WRIST_CAMERA_GEOM_PREFIX
from raiden.visualizer import _zed_wrist_cameras
from raiden.viz_utils import BimanualContourRenderer


def _wristcam_geoms(r, side):
    prefix = {"left": "L_", "right": "R_"}[side] + WRIST_CAMERA_GEOM_PREFIX
    return sum(
        (r._model.geom(g).name or "").startswith(prefix) for g in range(r._model.ngeom)
    )


def test_renderer_draws_zed_wrist_camera_only_where_asked():
    both = BimanualContourRenderer(None)  # default: both arms, as before
    assert _wristcam_geoms(both, "left") > 0 and _wristcam_geoms(both, "right") > 0
    left_only = BimanualContourRenderer(None, zed_wrist={"left": True, "right": False})
    assert _wristcam_geoms(left_only, "left") > 0
    assert _wristcam_geoms(left_only, "right") == 0


def test_zed_wrist_cameras_follows_camera_json(tmp_path):
    cfg = tmp_path / "camera.json"
    cfg.write_text(
        json.dumps(
            {
                "scene_camera": {"serial": 1, "type": "zed", "role": "scene"},
                "left_wrist_camera": {
                    "serial": "261922274249",
                    "type": "realsense",
                    "role": "left_wrist",
                },
                "right_wrist_camera": {
                    "serial": 2,
                    "type": "zed",
                    "role": "right_wrist",
                },
            }
        )
    )
    assert _zed_wrist_cameras(str(cfg)) == {"left": False, "right": True}
    assert _zed_wrist_cameras(str(tmp_path / "missing.json")) is None


def test_zed_wrist_cameras_draws_sim_cameras(tmp_path):
    # raiden-sim writes "sim" cameras that model the stations' ZED Mini wrist cameras.
    cfg = tmp_path / "camera.json"
    cfg.write_text(
        json.dumps(
            {
                "ego_camera": {
                    "serial": "sim:ego_camera",
                    "type": "sim",
                    "role": "scene",
                },
                "left_wrist_camera": {
                    "serial": "sim:left_wrist_camera",
                    "type": "sim",
                    "role": "left_wrist",
                },
            }
        )
    )
    # the left arm's sim ZED Mini is drawn; the right arm has no wrist camera
    assert _zed_wrist_cameras(str(cfg)) == {"left": True, "right": False}
