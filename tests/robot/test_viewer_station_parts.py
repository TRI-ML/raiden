"""The overlay's station parts: v3 base boards on their marker frame, in the arms' (i2rt) base frame, and each arm's
ZED Mini wrist camera + mount on link 6, left out of that camera's own view."""

import struct

import mujoco
import numpy as np
import pytest

from raiden import _xml_paths as xp
from raiden import robot_models
from raiden.viz_utils import BimanualContourRenderer


def _stl_vertices(path):
    data = path.read_bytes()
    (n,) = struct.unpack_from("<I", data, 80)
    tri = np.frombuffer(
        data,
        dtype=np.dtype([("n", "<3f4"), ("v", "<9f4"), ("a", "<u2")]),
        count=n,
        offset=84,
    )
    return tri["v"].reshape(-1, 3).astype(np.float64)


def _geom_vertices(m, d, g):
    mesh = m.geom_dataid[g]
    start, count = m.mesh_vertadr[mesh], m.mesh_vertnum[mesh]
    return (
        m.mesh_vert[start : start + count] @ d.geom_xmat[g].reshape(3, 3).T
        + d.geom_xpos[g]
    )


def _board_cfgs():
    from raiden.calibration.boards import load_bimanual_configs

    a1, a2 = load_bimanual_configs()
    return {
        "right": a1.links["larger_coarse_board"],
        "left": a2.links["larger_coarse_board_arm2"],
    }


@pytest.fixture(scope="module")
def renderer():
    T_right_in_left = np.eye(4)
    T_right_in_left[:3, 3] = [0.01, -0.6, 0.002]
    return BimanualContourRenderer(T_right_in_left, width=320)


@pytest.mark.parametrize("side", ["left", "right"])
def test_board_meshes_are_in_their_marker_frame(side, renderer):
    v = _stl_vertices(robot_models.path("board", side))
    half = _board_cfgs()[side].board_length / 2
    for corner in (
        [half, half, 0],
        [half, -half, 0],
        [-half, half, 0],
        [-half, -half, 0],
    ):
        # the printed marker square's corners, on the frame's xy plane
        assert np.linalg.norm(v - corner, axis=1).min() < 1e-4
    assert v[:, 2].min() == pytest.approx(
        -0.005, abs=3e-4
    )  # its 5 mm pad, below the marker face


@pytest.mark.parametrize("side", ["left", "right"])
def test_boards_sit_on_the_table_against_their_base(side, renderer):
    """Placed in i2rt's base frame (housing bottom = table): the board rests on the table and hooks over the base
    plate. In the calibration model's frame (10 mm higher) its underside would sit 10 mm below the table."""
    from raiden.calibration.base_frame import LEGACY_TO_RUNTIME
    from raiden.calibration.boards import link_to_aruco_transform

    m = renderer._model
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    prefix = "L_" if side == "left" else "R_"
    g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"{prefix}board_mount_geom")
    T_arm = renderer.T_arm_in_world[side]
    world = _geom_vertices(m, d, g)
    local = (world - T_arm[:3, 3]) @ T_arm[:3, :3]  # in the arm's base frame
    assert local[:, 2].min() == pytest.approx(0.0, abs=1e-3)
    # the hook reaches over the base plate's end (the base housing spans |y| <= 0.1 m)
    assert np.abs(local[:, 1]).min() < 0.1 - 0.01
    # the marker square is where the calibration puts the marker, moved into the runtime frame
    cfg = _board_cfgs()[side]
    T_aruco = T_arm @ LEGACY_TO_RUNTIME @ link_to_aruco_transform(cfg)
    in_board = (world - T_aruco[:3, 3]) @ T_aruco[:3, :3]
    half = cfg.board_length / 2
    for corner in ([half, half, 0], [-half, -half, 0]):
        assert np.linalg.norm(in_board - corner, axis=1).min() < 1e-4


@pytest.mark.parametrize("side", ["left", "right"])
def test_wrist_camera_rides_on_link6_and_keeps_the_kinematics(side):
    ml = mujoco.MjModel.from_xml_path(xp.get_yam_4310_linear_xml_path())
    mw = mujoco.MjModel.from_xml_path(xp.get_yam_4310_finray_xml_path(side))
    assert (ml.njnt, ml.nbody, ml.nsite) == (mw.njnt, mw.nbody, mw.nsite)
    dl, dw = mujoco.MjData(ml), mujoco.MjData(mw)
    q = np.array([0.3, 0.8, 0.6, -0.4, 0.2, 0.5])
    for m, d in ((ml, dl), (mw, dw)):
        d.qpos[:6] = q
        mujoco.mj_forward(m, d)
    assert np.allclose(dl.site_xpos[0], dw.site_xpos[0], atol=1e-9)
    names = {
        mw.geom(g).name: mw.body(mw.geom_bodyid[g]).name
        for g in range(mw.ngeom)
        if mw.geom(g).name.startswith(xp.WRIST_CAMERA_GEOM_PREFIX)
    }
    assert names == {
        f"{xp.WRIST_CAMERA_GEOM_PREFIX}zed_mini": "link_6",
        f"{xp.WRIST_CAMERA_GEOM_PREFIX}zed_mounter_{side}": "link_6",
    }
    # the camera sits ~19 cm from the grasp site, as the stations' wrist hand-eyes put their optical centres (18-19 cm)
    g = mujoco.mj_name2id(
        mw, mujoco.mjtObj.mjOBJ_GEOM, f"{xp.WRIST_CAMERA_GEOM_PREFIX}zed_mini"
    )
    gs = mujoco.mj_name2id(mw, mujoco.mjtObj.mjOBJ_SITE, "grasp_site")
    assert (
        0.16
        < np.linalg.norm(_geom_vertices(mw, dw, g).mean(0) - dw.site_xpos[gs])
        < 0.22
    )


def test_wrist_camera_variants():
    m = mujoco.MjModel.from_xml_path(xp.get_yam_4310_finray_xml_path())
    assert not any(
        m.geom(g).name.startswith(xp.WRIST_CAMERA_GEOM_PREFIX) for g in range(m.ngeom)
    )
    assert xp.get_yam_4310_finray_xml_path(None) == xp.get_yam_4310_finray_xml_path()
    assert xp.get_yam_4310_finray_xml_path("left") != xp.get_yam_4310_finray_xml_path(
        "right"
    )
    with pytest.raises(ValueError):
        xp.get_yam_4310_finray_xml_path("middle")


def test_renderer_puts_each_wrist_camera_on_its_own_arm(renderer):
    m = renderer._model
    for side, prefix in (("left", "L_"), ("right", "R_")):
        own = [
            g
            for g in range(m.ngeom)
            if (m.geom(g).name or "").startswith(prefix + xp.WRIST_CAMERA_GEOM_PREFIX)
        ]
        assert len(own) == 2
        assert all(m.body(m.geom_bodyid[g]).name == f"{prefix}link_6" for g in own)
        assert all(m.geom_group[g] == renderer._wrist_group[side] for g in own)
        assert all(renderer._geom_side[g] == (1 if side == "left" else 0) for g in own)


def test_a_wrist_view_leaves_out_its_own_camera(renderer):
    """From inside the left camera's body: with wrist='left' its body and mount are not drawn, without it they are."""
    try:
        mujoco.Renderer(renderer._model, height=32, width=32).close()
    except Exception as e:  # no GL context here (e.g. headless without MUJOCO_GL=egl)
        pytest.skip(f"no offscreen GL: {e}")
    m, d = renderer._model, mujoco.MjData(renderer._model)
    mujoco.mj_kinematics(m, d)
    g = mujoco.mj_name2id(
        m, mujoco.mjtObj.mjOBJ_GEOM, f"L_{xp.WRIST_CAMERA_GEOM_PREFIX}zed_mini"
    )
    T_cam = np.eye(4)
    T_cam[:3, 3] = d.geom_xpos[g]  # at the camera body's centre
    T_cam[:3, :3] = np.diag([1.0, -1.0, -1.0])  # looking down at the table
    K = np.array([[300.0, 0, 160], [0, 300.0, 90], [0, 0, 1]])
    own = {
        i
        for i in range(m.ngeom)
        if (m.geom(i).name or "").startswith(f"L_{xp.WRIST_CAMERA_GEOM_PREFIX}")
    }

    def seen(wrist):  # the geoms the renderer put in the scene it rendered
        renderer.contours(None, None, T_cam, K, (320, 180), wrist=wrist)
        scn = renderer._renderer.scene
        return {
            scn.geoms[i].objid
            for i in range(scn.ngeom)
            if scn.geoms[i].objtype == mujoco.mjtObj.mjOBJ_GEOM
        }

    assert own & seen(None)
    assert not own & seen("left")
