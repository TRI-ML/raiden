"""raiden.calibration.boards: the base boards' grids, marker frames and mounts, pinned to the values exo_redo gave."""

import cv2
import numpy as np
import pytest

from raiden import robot_models
from raiden.calibration import boards

# link_to_aruco_transform as exo_redo's ExoConfigs computed it (2c657af): the marker frame in the calibration model's
# base frame. The left board's x offset changes sign on the mirrored mount.
PINNED = {
    "right": [[0, -1, 0, 0.015], [1, 0, 0, 0.17553], [0, 0, 1, -0.0047]],
    "left_mirrored": [[0, -1, 0, 0.015], [1, 0, 0, -0.17543], [0, 0, 1, -0.0047]],
    "left_standard": [[0, -1, 0, 0.015], [1, 0, 0, 0.17543], [0, 0, 1, -0.0047]],
}


def _transform(rows):
    T = np.eye(4)
    T[:3] = rows
    return T


def test_marker_frames_are_where_the_calibration_puts_them():
    right, left = boards.load_bimanual_configs(verbose=False)
    _, left_std = boards.load_bimanual_configs("standard", verbose=False)
    for got, key in (
        (right.links[boards.RIGHT_BOARD], "right"),
        (left.links[boards.LEFT_BOARD], "left_mirrored"),
        (left_std.links[boards.LEFT_BOARD], "left_standard"),
    ):
        np.testing.assert_allclose(
            boards.link_to_aruco_transform(got), _transform(PINNED[key]), atol=1e-12
        )
    assert left.links[boards.LEFT_BOARD].mount == "mirrored"
    assert boards.DEFAULT_LEFT_BOARD_MOUNT == "mirrored"


def test_grids():
    assert boards.BOARD_LENGTH == pytest.approx(0.09353846153846154, abs=1e-15)
    for name, first in ((boards.RIGHT_BOARD, 217), (boards.LEFT_BOARD, 226)):
        grid = boards.board_grid(name)
        assert grid.getIds().ravel().tolist() == list(range(first, first + 9))
        corners = np.concatenate(grid.getObjPoints()).reshape(-1, 3)
        assert corners[:, :2].min() == pytest.approx(0.0, abs=1e-9)
        assert corners[:, :2].max() == pytest.approx(boards.BOARD_LENGTH, abs=1e-7)
        assert grid.getMarkerLength() == pytest.approx(boards.MARKER_LENGTH)


@pytest.mark.parametrize(
    "side, name", [("left", "LEFT_BOARD"), ("right", "RIGHT_BOARD")]
)
def test_the_marker_sheets_are_the_grids(side, name):
    sheet = cv2.imread(str(robot_models.path("board", f"marker_{side}")), 0)
    grid = boards.board_grid(getattr(boards, name))
    assert np.array_equal(sheet, grid.generateImage(sheet.shape[::-1]))


def test_mounts_are_named_options_and_copies():
    right, left = boards.load_bimanual_configs(verbose=False)
    boards.mirror_board_mount(left, verbose=False)  # idempotent
    assert left.links[boards.LEFT_BOARD].aruco_offset_pos[0] == pytest.approx(-175.43)
    left.links[boards.LEFT_BOARD].aruco_offset_pos[0] = 0.0
    _, again = boards.load_bimanual_configs(verbose=False)  # a fresh copy each call
    assert again.links[boards.LEFT_BOARD].aruco_offset_pos[0] == pytest.approx(-175.43)
    with pytest.raises(ValueError, match="mirrored"):
        boards.load_bimanual_configs("upside_down")


def test_a_board_facing_the_camera_is_found_at_its_distance():
    """do_est_aruco_pose on the board's own image, seen square-on: the board centre is on the optical axis."""
    name = boards.RIGHT_BOARD
    grid = boards.board_grid(name)
    size, margin, f = 600, 60, 900.0
    img = cv2.cvtColor(
        grid.generateImage((size, size), marginSize=margin), cv2.COLOR_GRAY2BGR
    )
    K = np.array([[f, 0, size / 2], [0, f, size / 2], [0, 0, 1.0]])
    depth = f * boards.BOARD_LENGTH / (size - 2 * margin)
    r = boards.do_est_aruco_pose(
        img, boards.ARUCO_DICT, grid, boards.BOARD_LENGTH, K, np.zeros(5)
    )
    assert r != -1 and len(r["corners"][0]) == 9
    np.testing.assert_allclose(r["est_aruco_pose"][:3, 3], [0, 0, depth], atol=2e-3)
    assert r["pose_vis"].shape == img.shape
