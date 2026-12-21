"""Wrist hand-eyes with encoder zero offsets: the camera pose is FK(q + dq) · E, and files without them are unchanged.

Covers the record format (raiden.calibration.joint_offsets), base_frame.stamp / to_runtime, and the three readers that
turn joints into a wrist camera pose: rd convert's per-frame extrinsics, the live viewer and the policy server."""

import json
import warnings

import numpy as np
import pytest
from scipy.spatial.transform import Rotation as Rot

from raiden.calibration import base_frame as bf
from raiden.calibration import joint_offsets as jo

DQ5 = np.radians(
    [0.15, 0.98, -1.94, 1.41, 1.0]
)  # the size of taro's right-wrist fit (joints 1-5)
Q_L = np.array([-0.30, 1.10, 0.90, -0.40, 0.25, 0.30])
Q_R = np.array([0.20, 0.80, 1.20, 0.30, -0.35, -0.50])


def _T(rv, t):
    T = np.eye(4)
    T[:3, :3] = Rot.from_rotvec(rv).as_matrix()
    T[:3, 3] = t
    return T


E_L = _T([0.02, -0.03, 1.55], [-0.13, -0.003, -0.114])
E_R = _T([-0.01, 0.04, -1.60], [-0.12, 0.004, -0.110])
T_RL = _T([0.003, -0.002, 0.004], [0.004, -0.585, 0.003])  # right base in left base


def _he(E, arm):
    return {
        "success": True,
        "rotation_matrix": E[:3, :3].tolist(),
        "translation_vector": E[:3, 3].tolist(),
        "reference_frame": f"{arm}_grasp_site",
    }


def _cal(offsets=True, fk_model=jo.RAIDEN_FK_MODEL):
    """a runtime-frame, stamped file; with offsets, both wrist hand-eyes carry DQ5 (the left one negated)"""
    cal = {
        "cameras": {
            "left_wrist_camera": {"hand_eye_calibration": _he(E_L, "left")},
            "right_wrist_camera": {"hand_eye_calibration": _he(E_R, "right")},
            "scene_camera": {
                "extrinsics": {
                    "success": True,
                    "rotation_matrix": np.eye(3).tolist(),
                    "translation_vector": [0.3, -0.3, 0.8],
                }
            },
        },
        "bimanual_transform": {"right_base_to_left_base": np.linalg.inv(T_RL).tolist()},
    }
    if offsets:
        cams = cal["cameras"]
        jo.set_joint_offsets(
            cams["left_wrist_camera"]["hand_eye_calibration"], -DQ5, fk_model
        )
        jo.set_joint_offsets(
            cams["right_wrist_camera"]["hand_eye_calibration"], DQ5, fk_model
        )
    return bf.stamp(cal)


def _dq(arm):
    return np.r_[DQ5 if arm == "right" else -DQ5, 0.0]


@pytest.fixture(scope="module")
def kin():
    try:
        from i2rt.robots.kinematics import Kinematics

        from raiden._xml_paths import get_yam_4310_linear_xml_path

        return Kinematics(get_yam_4310_linear_xml_path(), "grasp_site")
    except Exception as e:  # i2rt not installed
        pytest.skip(f"i2rt unavailable: {e}")


def _fk(kin, q6):
    q = np.zeros(kin._configuration.model.nq)
    q[:6] = q6
    return np.asarray(kin.fk(q), dtype=np.float64)


# ── the record ──────────────────────────────────────────────────────────────
def test_file_without_offsets_reads_as_none():
    he = _cal(offsets=False)["cameras"]["right_wrist_camera"]["hand_eye_calibration"]
    assert jo.hand_eye_joint_offsets(he) is None
    assert jo.hand_eye_joint_offsets(None) is None
    q = np.arange(7.0)
    assert jo.offset_joints(q, None) is q


def test_set_and_read_offsets():
    he = _cal()["cameras"]["right_wrist_camera"]["hand_eye_calibration"]
    assert he[jo.FK_MODEL] == jo.RAIDEN_FK_MODEL and len(he[jo.OFFSETS]) == 6
    dq = jo.hand_eye_joint_offsets(he, "right_wrist_camera")
    assert np.allclose(dq, _dq("right")) and dq[5] == 0.0
    q7 = np.r_[Q_R, 0.7]
    out = jo.offset_joints(q7, dq)
    assert np.allclose(out[:6], Q_R + dq) and out[6] == 0.7  # the gripper is not offset
    assert np.array_equal(q7, np.r_[Q_R, 0.7])  # the input is untouched
    frames = np.tile(q7, (4, 1)).astype(np.float32)
    assert np.allclose(jo.offset_joints(frames, dq)[:, :6], Q_R + dq, atol=1e-6)


def test_fit_on_another_chain_is_refused():
    he = _cal(fk_model=jo.YAM_PRO_FINRAY_FK_MODEL)["cameras"]["right_wrist_camera"][
        "hand_eye_calibration"
    ]
    with pytest.raises(ValueError, match="yam_pro_finray"):
        jo.hand_eye_joint_offsets(he, "right_wrist_camera")
    he = _he(E_R, "right")
    he[jo.FK_MODEL] = (
        jo.YAM_PRO_FINRAY_FK_MODEL
    )  # a hand-eye alone, fitted on that chain
    with pytest.raises(ValueError):
        jo.hand_eye_joint_offsets(he)
    he[jo.FK_MODEL] = jo.RAIDEN_FK_MODEL  # tagged with Raiden's chain, no offsets
    assert jo.hand_eye_joint_offsets(he) is None


def test_malformed_offsets_are_refused():
    he = _he(E_R, "right")
    he[jo.OFFSETS] = DQ5.tolist() + [0.0]  # no fk_model
    with pytest.raises(ValueError, match="fk_model"):
        jo.hand_eye_joint_offsets(he)
    he[jo.FK_MODEL] = jo.RAIDEN_FK_MODEL
    he[jo.OFFSETS] = DQ5.tolist()  # 5 values in the file: say all six
    with pytest.raises(ValueError):
        jo.hand_eye_joint_offsets(he)
    he[jo.OFFSETS] = [0.0, float("nan"), 0, 0, 0, 0]
    with pytest.raises(ValueError):
        jo.hand_eye_joint_offsets(he)
    with pytest.raises(ValueError):
        jo.set_joint_offsets(_he(E_R, "right"), [0.1, 0.2])


def test_hand_written_offsets_without_check_are_used():
    he = _he(E_R, "right")
    he.update({jo.OFFSETS: _dq("right").tolist(), jo.FK_MODEL: jo.RAIDEN_FK_MODEL})
    assert np.allclose(jo.hand_eye_joint_offsets(he), _dq("right"))


def test_hand_eye_rewritten_in_place_drops_its_offsets():
    """code that doesn't know about dq updates E but keeps the other keys: that E was fitted without dq"""
    he = _cal()["cameras"]["right_wrist_camera"]["hand_eye_calibration"]
    he["translation_vector"] = [-0.125, 0.0, -0.111]
    with pytest.warns(UserWarning, match="rewritten"):
        assert jo.hand_eye_joint_offsets(he, "right_wrist_camera") is None


# ── base_frame ──────────────────────────────────────────────────────────────
def test_stamp_and_to_runtime_keep_offsets():
    cal = _cal()
    he = cal["cameras"]["right_wrist_camera"]["hand_eye_calibration"]
    keys = {k: he[k] for k in (jo.OFFSETS, jo.FK_MODEL, jo.CHECK)}
    assert (
        he["frame"] == bf.RUNTIME
    )  # stamp digests E only and leaves the offsets alone
    assert bf.record_frame(cal, he, bf._numbers(he)) == bf.RUNTIME
    assert bf.to_runtime(cal) is cal  # already runtime: a no-op
    again = bf.stamp(json.loads(json.dumps(cal)))  # through JSON and re-stamped
    he2 = again["cameras"]["right_wrist_camera"]["hand_eye_calibration"]
    assert {k: he2[k] for k in keys} == keys
    assert np.allclose(jo.hand_eye_joint_offsets(he2), _dq("right"))


def test_to_runtime_legacy_hand_eye_with_offsets_uses_fk_of_q_plus_dq():
    def fk(q):
        q = np.asarray(q, float)
        return _T(
            [0.4 * q[0], 0.3 * q[1], 0.5 * q[2]], [0.3 + 0.05 * q[3], 0.05 * q[4], 0.25]
        )

    cal = {
        "cameras": {"right_wrist_camera": {"hand_eye_calibration": _he(E_R, "right")}}
    }
    c = cal["cameras"]["right_wrist_camera"]
    c["capture_joint_state"] = np.r_[Q_R, 0.9].tolist()
    jo.set_joint_offsets(c["hand_eye_calibration"], DQ5)  # unstamped file: legacy frame
    out = bf.to_runtime(cal, fk=fk)
    he1 = out["cameras"]["right_wrist_camera"]["hand_eye_calibration"]
    G = fk(np.r_[Q_R + _dq("right"), 0.9])
    # at the capture pose the camera, FK(q + dq) @ E, moves up exactly 10 mm in the base frame
    assert np.allclose((G @ bf._T(he1))[:3, 3] - (G @ E_R)[:3, 3], [0, 0, 0.010])
    assert np.allclose((G @ bf._T(he1))[:3, :3], (G @ E_R)[:3, :3])
    with warnings.catch_warnings():
        warnings.simplefilter(
            "error"
        )  # the check was re-sealed: dq still pairs with the new E
        assert np.allclose(jo.hand_eye_joint_offsets(he1), _dq("right"))


# ── readers: converter, live viewer, policy server ──────────────────────────
def _lowdim(tmp_path, cal):
    """rd convert's per-frame table (raiden.dataset.frames) as per-frame dicts."""
    from raiden.dataset import geometry
    from raiden.dataset.frames import build_frame_table

    n = 4
    ts = 1_700_000_000_000_000_000 + np.arange(n, dtype=np.int64) * 33_000_000
    q_l = np.stack([Q_L + 0.05 * k for k in range(n)])
    q_r = np.stack([Q_R - 0.04 * k for k in range(n)])
    grip = np.full((n, 1), 0.5)
    robot = {
        "timestamps": ts,
        "follower_l_joint_pos": q_l,
        "follower_r_joint_pos": q_r,
        "follower_l_joint_pos_7d": np.c_[q_l, grip],
        "follower_r_joint_pos_7d": np.c_[q_r, grip],
        "follower_l_joint_cmd": np.c_[q_l + 0.01, grip],
        "follower_r_joint_cmd": np.c_[q_r - 0.01, grip],
    }
    cams = ["left_wrist_camera", "right_wrist_camera", "scene_camera"]
    roles = {c: geometry.camera_role(c) for c in cams}
    t = build_frame_table(
        robot,
        ts,
        {c: ts for c in cams},
        cams,
        roles,
        geometry.normalize_calibration(cal),
    )
    c = t.columns
    frames = [
        {
            "extrinsics": {k: c[f"extrinsics.{k}"][i].reshape(4, 4) for k in cams},
            "joints": c["observation.joint_pos"][i],
            "action": c["action.ee_pose"][i],
            "actual_poses": c["observation.ee_pose"][i],
            "action_joints": c["action.joint_cmd"][i],
        }
        for i in range(n)
    ]
    return frames, q_l, q_r


FLIP = np.diag([-1.0, -1.0, 1.0, 1.0])


def test_converter_wrist_extrinsics(kin, tmp_path):
    with_dq, q_l, q_r = _lowdim(tmp_path / "a", _cal(offsets=True))
    without, _, _ = _lowdim(tmp_path / "b", _cal(offsets=False))
    moved = []
    for i, (a, b) in enumerate(zip(with_dq, without)):
        L_a, L_b = (
            a["extrinsics"]["left_wrist_camera"],
            b["extrinsics"]["left_wrist_camera"],
        )
        R_a, R_b = (
            a["extrinsics"]["right_wrist_camera"],
            b["extrinsics"]["right_wrist_camera"],
        )
        assert np.allclose(L_a, _fk(kin, q_l[i] + _dq("left")) @ E_L, atol=1e-5)
        assert np.allclose(
            R_a, T_RL @ _fk(kin, q_r[i] + _dq("right")) @ E_R @ FLIP, atol=1e-5
        )
        assert np.allclose(
            L_b, _fk(kin, q_l[i]) @ E_L, atol=1e-5
        )  # no offsets: FK(q) @ E as before
        assert np.allclose(R_b, T_RL @ _fk(kin, q_r[i]) @ E_R @ FLIP, atol=1e-5)
        moved.append(np.linalg.norm(R_a[:3, 3] - R_b[:3, 3]))
        # the offsets touch the wrist camera poses only
        assert np.array_equal(
            a["extrinsics"]["scene_camera"], b["extrinsics"]["scene_camera"]
        )
        for key in ("joints", "action", "actual_poses", "action_joints"):
            assert np.array_equal(a[key], b[key]), key
    assert min(moved) > 0.005  # ~2 deg of offsets move the right camera by many mm


def test_converter_refuses_a_fit_on_another_chain(tmp_path):
    with pytest.raises(ValueError, match="yam_pro_finray"):
        _lowdim(tmp_path, _cal(fk_model=jo.YAM_PRO_FINRAY_FK_MODEL))


def _viewer(tmp_path, cal):
    from raiden.visualizer import LiveVisualizer

    path = tmp_path / "calibration_results.json"
    path.write_text(json.dumps(cal))
    v = LiveVisualizer(
        overlay_mode=True
    )  # overlay mode: poses only, nothing logged in 3D
    v._load_calibration(str(path))
    for name in ("left_wrist_camera", "right_wrist_camera"):
        v._cam_3d_path[name] = f"world/cam_{name}"
    return v


def test_live_viewer_wrist_pose(kin, tmp_path):
    for offsets in (True, False):
        v = _viewer(tmp_path, _cal(offsets=offsets))
        v._update_wrist_camera("left", np.r_[Q_L, 0.5])
        v._update_wrist_camera("right", np.r_[Q_R, 0.5])
        dl = _dq("left") if offsets else 0.0
        dr = _dq("right") if offsets else 0.0
        assert np.allclose(
            v._last_cam_pose["left_wrist_camera"], _fk(kin, Q_L + dl) @ E_L
        )
        assert np.allclose(v._wrist_cam_local["right"], _fk(kin, Q_R + dr) @ E_R)
        T_rl = np.linalg.inv(
            np.asarray(_cal()["bimanual_transform"]["right_base_to_left_base"])
        )
        assert np.allclose(
            v._last_cam_pose["right_wrist_camera"], T_rl @ _fk(kin, Q_R + dr) @ E_R
        )


def test_live_viewer_skips_a_fit_on_another_chain(tmp_path, capsys):
    v = _viewer(tmp_path, _cal(fk_model=jo.YAM_PRO_FINRAY_FK_MODEL))
    assert (
        "right_wrist_camera" not in v._T_cam2ee
        and "not drawing" in capsys.readouterr().out
    )
    v._update_wrist_camera("right", np.r_[Q_R, 0.5])
    assert "right_wrist_camera" not in v._last_cam_pose


def _server(cal):
    pytest.importorskip("chiral")
    from raiden import server as srv

    s = srv.RaidenPolicyServer.__new__(
        srv.RaidenPolicyServer
    )  # no cameras, robot or sockets

    class _Cams:
        def list_camera_names(self):
            return ["left_wrist_camera", "right_wrist_camera", "scene_camera"]

    s._calibration = cal
    s._raiden_cam_cfg = _Cams()
    s._cam_handles, s._resize = {}, None
    s._cam_intrinsics, s._cam_extrinsics, s._T_cam2ee, s._wrist_dq = {}, {}, {}, {}
    s._T_left_base_from_right_base = None
    s._prepare_camera_transforms()
    return s


def test_policy_server_wrist_extrinsics(kin):
    for offsets in (True, False):
        s = _server(_cal(offsets=offsets))
        q_l, q_r = np.r_[Q_L, 0.5], np.r_[Q_R, 0.5]
        dl = _dq("left") if offsets else 0.0
        dr = _dq("right") if offsets else 0.0
        T_l = s._compute_extrinsics("left_wrist_camera", q_r, q_l)
        T_r = s._compute_extrinsics("right_wrist_camera", q_r, q_l)
        assert np.allclose(T_l, _fk(kin, Q_L + dl) @ E_L)
        assert np.allclose(T_r, T_RL @ _fk(kin, Q_R + dr) @ E_R @ FLIP)
        assert np.array_equal(q_l, np.r_[Q_L, 0.5])  # the measured joints are untouched
        assert np.allclose(
            s._compute_extrinsics("scene_camera", q_r, q_l)[:3, 3], [0.3, -0.3, 0.8]
        )
        assert bool(s._wrist_dq) == offsets


def test_policy_server_refuses_a_fit_on_another_chain():
    with pytest.raises(ValueError, match="yam_pro_finray"):
        _server(_cal(fk_model=jo.YAM_PRO_FINRAY_FK_MODEL))
