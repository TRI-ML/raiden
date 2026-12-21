"""The viewers' Fin-Ray model: i2rt's YAM + linear-4310 with the stock jaws swapped for the Fin-Ray parts, same
kinematics, chosen by rig_config/gripper.json (Fin-Ray by default)."""

import json

import mujoco
import numpy as np
import pytest

from raiden import _config
from raiden import _xml_paths as xp


def _model(path):
    m = mujoco.MjModel.from_xml_path(path)
    return m, mujoco.MjData(m)


def test_finray_model_keeps_the_kinematics_and_swaps_the_jaws():
    ml, dl = _model(xp.get_yam_4310_linear_xml_path())
    mf, df = _model(xp.get_yam_4310_finray_xml_path())
    assert (ml.njnt, ml.nbody, ml.nsite) == (mf.njnt, mf.nbody, mf.nsite)
    q = np.array([0.3, 0.8, 0.6, -0.4, 0.2, 0.5])
    for m, d in ((ml, dl), (mf, df)):
        d.qpos[:6] = q
        mujoco.mj_forward(m, d)
    site = mujoco.mj_name2id(mf, mujoco.mjtObj.mjOBJ_SITE, "grasp_site")
    assert np.allclose(dl.site_xpos[site], df.site_xpos[site], atol=1e-9)  # same FK
    for tip in ("tip_left", "tip_right"):
        b = mujoco.mj_name2id(mf, mujoco.mjtObj.mjOBJ_BODY, tip)
        names = sorted(
            mf.geom(g).name for g in range(mf.ngeom) if mf.geom_bodyid[g] == b
        )
        assert len(names) == 3 and all(n.startswith(tip) for n in names)
        assert any("finray_mated" in n for n in names) and any(
            "adapter" in n for n in names
        )


def test_the_fingers_move_with_the_slides():
    mf, df = _model(xp.get_yam_4310_finray_xml_path())
    g = mujoco.mj_name2id(mf, mujoco.mjtObj.mjOBJ_GEOM, "tip_left_finray_mated")
    j = mujoco.mj_name2id(
        mf, mujoco.mjtObj.mjOBJ_JOINT, mf.joint(mf.body_jntadr[mf.geom_bodyid[g]]).name
    )
    mujoco.mj_forward(mf, df)
    closed = df.geom_xpos[g].copy()
    df.qpos[mf.jnt_qposadr[j]] = mf.jnt_range[j][1]
    mujoco.mj_forward(mf, df)
    assert np.linalg.norm(df.geom_xpos[g] - closed) == pytest.approx(
        mf.jnt_range[j][1], abs=1e-6
    )


def test_gripper_setting(monkeypatch, tmp_path):
    monkeypatch.delenv("RAIDEN_GRIPPER", raising=False)
    monkeypatch.setattr(_config, "USER_RIG_CONFIG_DIR", tmp_path)
    assert _config.gripper() == "finray"  # the repo default
    (tmp_path / "gripper.json").write_text(json.dumps({"gripper": "linear_4310"}))
    assert _config.gripper() == "linear_4310"  # a station's own copy wins
    assert xp.get_yam_viz_xml_path() == xp.get_yam_4310_linear_xml_path()
    assert xp.get_yam_viz_xml_path("left") == xp.get_yam_xml_path("linear_4310", "left")
    monkeypatch.setenv("RAIDEN_GRIPPER", "finray")
    assert xp.get_yam_viz_xml_path() == xp.get_yam_4310_finray_xml_path()
    assert (
        xp.get_yam_viz_xml_path(gripper="linear_4310")
        == xp.get_yam_4310_linear_xml_path()
    )
    monkeypatch.setenv("RAIDEN_GRIPPER", "crank")
    with pytest.raises(ValueError):
        _config.gripper()
