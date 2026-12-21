"""Both grippers (raiden.robot_models.GRIPPERS) on i2rt's YAM: same kinematics, each with its own jaws, the wrist
camera on either, and the VR grasp point between the jaws."""

import mujoco
import numpy as np
import pytest

from raiden import _xml_paths as xp
from raiden import robot_models

GRIPPERS = sorted(robot_models.GRIPPERS)
Q = np.array([0.3, 0.8, 0.6, -0.4, 0.2, 0.5])


def _model(gripper, side=None):
    m = mujoco.MjModel.from_xml_path(xp.get_yam_xml_path(gripper, side))
    d = mujoco.MjData(m)
    d.qpos[:6] = Q
    mujoco.mj_forward(m, d)
    return m, d


@pytest.mark.parametrize("side", [None, "left", "right"])
@pytest.mark.parametrize("gripper", GRIPPERS)
def test_every_gripper_keeps_i2rts_kinematics(gripper, side):
    ml, dl = _model("linear_4310")
    m, d = _model(gripper, side)
    assert (ml.njnt, ml.nbody, ml.nsite) == (m.njnt, m.nbody, m.nsite)
    np.testing.assert_allclose(d.site_xpos, dl.site_xpos, atol=1e-12)
    np.testing.assert_allclose(d.xpos, dl.xpos, atol=1e-12)
    cams = {
        m.geom(g).name
        for g in range(m.ngeom)
        if m.geom(g).name.startswith(xp.WRIST_CAMERA_GEOM_PREFIX)
    }
    assert cams == (
        set()
        if side is None
        else {
            f"{xp.WRIST_CAMERA_GEOM_PREFIX}zed_mini",
            f"{xp.WRIST_CAMERA_GEOM_PREFIX}zed_mounter_{side}",
        }
    )


def test_the_stock_jaws_are_i2rts_model():
    assert xp.get_yam_xml_path("linear_4310") == xp.get_yam_4310_linear_xml_path()
    assert xp.get_yam_xml_path("finray") == xp.get_yam_4310_finray_xml_path()
    m, _ = _model("linear_4310", "left")
    jaws = {
        m.mesh(m.geom_dataid[g]).name
        for g in range(m.ngeom)
        if m.body(m.geom_bodyid[g]).name in ("tip_left", "tip_right")
    }
    assert jaws == {"tip_left", "tip_right"}  # i2rt's own jaw meshes


def test_an_unknown_gripper_or_side_is_refused():
    with pytest.raises(ValueError, match="linear_4310"):
        xp.get_yam_xml_path("crank_4310")
    with pytest.raises(ValueError):
        xp.get_yam_xml_path("linear_4310", "middle")


def _jaw_spans(m, d):
    """Each jaw's extent along the gripper axis (tcp_site z) and its xy, in the tcp_site frame."""
    tcp = m.site("tcp_site").id
    R, p = d.site_xmat[tcp].reshape(3, 3), d.site_xpos[tcp]
    spans = []
    for body in ("tip_left", "tip_right"):
        pts = []
        for g in range(m.ngeom):
            if m.body(m.geom_bodyid[g]).name != body or m.geom_dataid[g] < 0:
                continue
            mesh = m.geom_dataid[g]
            v = m.mesh_vert[
                m.mesh_vertadr[mesh] : m.mesh_vertadr[mesh] + m.mesh_vertnum[mesh]
            ]
            pts.append(((v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]) - p) @ R)
        spans.append(np.concatenate(pts))
    return spans


@pytest.mark.parametrize("gripper", GRIPPERS)
def test_the_vr_grasp_point_is_between_the_jaws(gripper):
    """On the gripper axis, inside both jaws' reach and within 10 mm of their tips (Fin-Ray: 3.6 mm, between the
    fingertips; stock jaws: i2rt's own grasp_site, 10.0 mm in)."""
    m, d = _model(gripper)
    d.qpos[:6] = 0
    mujoco.mj_kinematics(m, d)
    z = robot_models.GRIPPERS[gripper].grasp_point_m
    jaws = _jaw_spans(m, d)
    tips = min(j[:, 2].max() for j in jaws)
    assert max(j[:, 2].min() for j in jaws) < z < tips
    assert tips - z < 0.011
    if gripper == "linear_4310":
        gs = m.site("grasp_site").id
        tcp = m.site("tcp_site").id
        local = (d.site_xpos[gs] - d.site_xpos[tcp]) @ d.site_xmat[tcp].reshape(3, 3)
        np.testing.assert_allclose(local, [0, 0, z], atol=1e-6)
