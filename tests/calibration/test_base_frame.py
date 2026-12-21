"""raiden.calibration.base_frame: the calibration-model -> runtime base-frame conversion."""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from raiden.calibration import base_frame as bf

REPO = Path(__file__).resolve().parents[2]


def _cal():
    T_cam = np.eye(4)
    T_cam[:3, 3] = [0.04, -0.27, 0.61]
    T_rl = np.eye(4)
    T_rl[:3, 3] = [0.004, -0.585, 0.003]
    T_rl[:3, :3] = (
        __import__("scipy.spatial.transform", fromlist=["Rotation"])
        .Rotation.from_euler("xyz", [0.3, -0.2, 0.5], degrees=True)
        .as_matrix()
    )
    E = np.eye(4)
    E[:3, 3] = [-0.13, -0.003, -0.114]
    return {
        "cameras": {
            "ego_camera": {
                "extrinsics": {
                    "rotation_matrix": T_cam[:3, :3].tolist(),
                    "translation_vector": T_cam[:3, 3].tolist(),
                }
            },
            "left_wrist_camera": {
                "type": "wrist_one_shot",
                "capture_joint_state": [-0.64, 1.22, 1.27, -1.58, 0.15, -0.82, 0.99],
                "hand_eye_calibration": {
                    "rotation_matrix": E[:3, :3].tolist(),
                    "translation_vector": E[:3, 3].tolist(),
                },
            },
        },
        "bimanual_transform": {"right_base_to_left_base": np.linalg.inv(T_rl).tolist()},
    }


def _fk(q):
    T = np.eye(4)
    T[:3, :3] = (
        __import__("scipy.spatial.transform", fromlist=["Rotation"])
        .Rotation.from_rotvec(np.asarray(q[:3]))
        .as_matrix()
    )
    T[:3, 3] = [0.3, 0.0, 0.2]
    return T


def test_static_camera_raised_10mm_and_idempotent():
    out = bf.to_runtime(_cal(), fk=_fk)
    assert out["base_frame"] == bf.RUNTIME
    t = np.asarray(out["cameras"]["ego_camera"]["extrinsics"]["translation_vector"])
    assert np.allclose(t, [0.04, -0.27, 0.62])
    assert bf.to_runtime(out, fk=_fk) is out  # second call is a no-op


def test_wrist_hand_eye_rederived_from_capture():
    cal = _cal()
    out = bf.to_runtime(cal, fk=_fk)
    he0 = cal["cameras"]["left_wrist_camera"]["hand_eye_calibration"]
    he1 = out["cameras"]["left_wrist_camera"]["hand_eye_calibration"]
    E0 = bf._T(he0)
    E1 = bf._T(he1)
    G = _fk(cal["cameras"]["left_wrist_camera"]["capture_joint_state"])
    # at the capture pose the camera moves up exactly 10 mm in the base frame
    assert np.allclose((G @ E1)[:3, 3] - (G @ E0)[:3, 3], [0, 0, 0.010])
    assert np.allclose((G @ E1)[:3, :3], (G @ E0)[:3, :3])


def test_bimanual_conjugated_and_frame_queries_roundtrip():
    cal = _cal()
    out = bf.to_runtime(cal, fk=_fk)
    T_leg = bf.right_in_left(cal, bf.LEGACY)
    T_run = bf.right_in_left(out, bf.RUNTIME)
    assert np.allclose(bf.LEGACY_TO_RUNTIME @ T_leg @ bf.RUNTIME_TO_LEGACY, T_run)
    assert np.allclose(bf.right_in_left(out, bf.LEGACY), T_leg)
    assert np.allclose(
        bf.camera_in_left(out, "ego_camera", bf.LEGACY),
        bf.camera_in_left(cal, "ego_camera", bf.LEGACY),
    )


def _base_span(xml_path):
    """The base housing mesh's extent in the arm's base frame: (min xyz, max xyz)."""
    m = mujoco.MjModel.from_xml_path(str(xml_path))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    g = [
        g
        for g in range(m.ngeom)
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and m.geom_bodyid[g] in (0, 1)
    ][0]
    mid = m.geom_dataid[g]
    v = m.mesh_vert[m.mesh_vertadr[mid] : m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
    w = v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
    return w.min(0), w.max(0)


# The calibration model's base housing (the MuJoCo-Menagerie YAM copy fidex's board offsets were written against,
# model2.stl on body "arm"), measured before that copy left the repo: x +-35 mm, y +-100 mm, z -10.0 ... +63.1 mm.
LEGACY_BASE_SPAN = (np.array([-0.035, -0.1, -0.0100]), np.array([0.035, 0.1, 0.0631]))


def test_offset_matches_the_two_models():
    """i2rt's base housing is the same part as the calibration model's, LEGACY_TO_RUNTIME_Z_M lower in its frame."""
    try:
        from raiden._xml_paths import get_yam_4310_linear_xml_path

        runtime_xml = get_yam_4310_linear_xml_path()
    except Exception as e:  # i2rt not installed
        pytest.skip(f"i2rt unavailable: {e}")
    lo, hi = _base_span(runtime_xml)
    legacy_lo, legacy_hi = LEGACY_BASE_SPAN
    assert np.allclose(hi - lo, legacy_hi - legacy_lo, atol=2e-4)  # same part
    shift = lo - legacy_lo
    assert np.allclose(shift[:2], 0.0, atol=2e-4)
    assert abs(shift[2] - bf.LEGACY_TO_RUNTIME_Z_M) < 2e-4, (lo, hi)


def test_apply_registry_uses_the_session_delta_and_station_wrists():
    import importlib.util
    import sys

    spec = importlib.util.spec_from_file_location(
        "mig", REPO / "raiden/calibration/migrate.py"
    )
    sys.modules.setdefault("raiden.calibration.base_frame", bf)
    mig = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mig)
    cal = _cal()
    key = mig.snapshot_key(cal)
    delta = np.eye(4)
    delta[:3, 3] = [0.002, -0.001, 0.0]
    E = np.eye(4)
    E[:3, 3] = [-0.12, 0.0, -0.11]
    reg = {
        "station_name": "test",
        "sessions": {
            key: {"ego_camera": {"method": "arm_refit", "delta": delta.tolist()}}
        },
        "station_wide": {
            "wrist": {
                "left_wrist_camera": {
                    "hand_eye": {
                        "rotation_matrix": E[:3, :3].tolist(),
                        "translation_vector": E[:3, 3].tolist(),
                    }
                }
            }
        },
    }
    bf._default_fk = lambda: _fk
    out = mig.apply_registry(cal, reg)
    t = np.asarray(out["cameras"]["ego_camera"]["extrinsics"]["translation_vector"])
    assert np.allclose(t, [0.042, -0.271, 0.62])  # frame fix, then the session delta
    assert np.allclose(
        out["cameras"]["left_wrist_camera"]["hand_eye_calibration"][
            "translation_vector"
        ],
        E[:3, 3],
    )
    assert out["migration"]["session_found"] and mig.snapshot_key(cal) == key


# ── per-record stamps: code that predates them can't relabel what it writes ──
def _legacy_ego():
    return _cal()["cameras"]["ego_camera"]["extrinsics"]


def test_stamped_file_is_left_alone():
    out = bf.to_runtime(_cal(), fk=_fk)
    assert (
        out[bf.STAMPED]
        and out["cameras"]["ego_camera"]["extrinsics"]["frame"] == bf.RUNTIME
    )
    again = bf.to_runtime(out, fk=_fk)
    assert np.allclose(
        bf.camera_in_left(again, "ego_camera"), bf.camera_in_left(out, "ego_camera")
    )
    assert np.allclose(bf.right_in_left(again), bf.right_in_left(out))


def test_unpatched_writer_replacing_a_camera_is_read_as_legacy():
    """the old fidex writer replaces cams[name] wholesale and keeps the file's top-level keys"""
    out = bf.to_runtime(_cal(), fk=_fk)
    wrist_before = bf.to_runtime(out, fk=_fk)["cameras"]["left_wrist_camera"][
        "hand_eye_calibration"
    ]
    out["cameras"]["ego_camera"] = {"extrinsics": _legacy_ego()}
    fixed = bf.to_runtime(out, fk=_fk)
    assert np.allclose(
        bf.camera_in_left(fixed, "ego_camera"),
        bf.camera_in_left(bf.to_runtime(_cal(), fk=_fk), "ego_camera"),
    )
    assert np.allclose(
        fixed["cameras"]["left_wrist_camera"]["hand_eye_calibration"][
            "translation_vector"
        ],
        wrist_before["translation_vector"],
    )
    assert np.allclose(
        bf.camera_in_left(out, "ego_camera"), bf.camera_in_left(fixed, "ego_camera")
    )  # readers see it right too


def test_unpatched_writer_updating_numbers_in_place_is_read_as_legacy():
    out = bf.to_runtime(_cal(), fk=_fk)
    ext = out["cameras"]["ego_camera"]["extrinsics"]
    ext["translation_vector"] = _legacy_ego()[
        "translation_vector"
    ]  # stamp kept, numbers no longer match it
    assert (
        bf.record_frame(out, ext, [ext["rotation_matrix"], ext["translation_vector"]])
        == bf.LEGACY
    )
    assert np.isclose(
        bf.camera_in_left(out, "ego_camera")[2, 3]
        - _legacy_ego()["translation_vector"][2],
        bf.LEGACY_TO_RUNTIME_Z_M,
    )


def test_unpatched_bimanual_is_read_as_legacy():
    out = bf.to_runtime(_cal(), fk=_fk)
    out["bimanual_transform"] = {
        "right_base_to_left_base": _cal()["bimanual_transform"][
            "right_base_to_left_base"
        ],
        "method": "fidex board solve",
    }
    assert np.allclose(
        bf.right_in_left(out), bf.right_in_left(bf.to_runtime(_cal(), fk=_fk))
    )


def test_files_from_before_the_stamps_follow_their_label():
    cal = _cal()
    cal["base_frame"] = (
        bf.RUNTIME
    )  # written by the patch before stamps existed: trusted as runtime
    assert np.allclose(
        bf.camera_in_left(cal, "ego_camera")[:3, 3], _legacy_ego()["translation_vector"]
    )
    out = bf.to_runtime(cal, fk=_fk)
    assert np.allclose(
        out["cameras"]["ego_camera"]["extrinsics"]["translation_vector"],
        _legacy_ego()["translation_vector"],
    )
    assert out[bf.STAMPED]


def test_autocal_writer_keeps_other_camera_keys_and_stamps(tmp_path):
    """save_bimanual_calibration_json replaces a static camera's intrinsics/extrinsics, nothing else"""
    import json

    from raiden.calibration.fidex import save_bimanual_calibration_json

    out = tmp_path / "calibration_results.json"
    cal = bf.to_runtime(_cal(), fk=_fk)
    cal["cameras"]["ego_camera"]["stereo"] = {"disparity_offset_px": -1.2}
    out.write_text(json.dumps(cal))
    T = np.eye(4)
    T[:3, 3] = [0.05, -0.25, 0.60]
    h = {
        "name": "ego_camera",
        "K": np.eye(3),
        "dist": np.zeros(5),
        "K_viz": None,
        "viz_size": None,
    }
    save_bimanual_calibration_json(
        {"ego_camera": {"T_cam_in_arm2_base": T, "T_cam_in_arm1_base": None}},
        [h],
        "HD1080",
        out,
    )
    new = json.loads(out.read_text())
    assert new["cameras"]["ego_camera"]["stereo"] == {"disparity_offset_px": -1.2}
    assert bf._all_runtime(new)
    assert np.isclose(
        bf.camera_in_left(new, "ego_camera")[2, 3], 0.61
    )  # the board solve, raised into the runtime frame
