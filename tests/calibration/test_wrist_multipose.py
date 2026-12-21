"""raiden.calibration.wrist_multipose and the full calibration's wrist step: several poses solved together, and the
wrist hand-eyes left alone unless asked."""

import inspect

import numpy as np
from scipy.spatial.transform import Rotation as Rot

from raiden.calibration import wrist_multipose as wm

K = np.array([[731.0, 0, 640], [0, 731.0, 360], [0, 0, 1]])


def _T(rv, t):
    T = np.eye(4)
    T[:3, :3] = Rot.from_rotvec(rv).as_matrix()
    T[:3, 3] = t
    return T


def _fk(q):
    """a toy arm: the grasp frame turns and moves with the joints"""
    q = np.asarray(q, float)
    return _T(
        [0.4 * q[0], 0.3 * q[1], 0.5 * q[2]],
        [0.30 + 0.05 * q[3], 0.05 * q[4], 0.25 + 0.04 * q[5]],
    )


def _board():
    g = np.linspace(-0.045, 0.045, 6)
    return np.array([[x, y, 0.0] for x in g for y in g])


def _observations(E, poses, joints_for=None):
    """board corners as the camera FK(q) @ E sees them; joints_for(k) = the joints recorded with pose k's frames"""
    X = _board()
    obs = []
    for k, q in enumerate(poses):
        Tcb = np.linalg.inv(_fk(q) @ E)
        c = X @ Tcb[:3, :3].T + Tcb[:3, 3]
        img = np.c_[
            K[0, 0] * c[:, 0] / c[:, 2] + K[0, 2], K[1, 1] * c[:, 1] / c[:, 2] + K[1, 2]
        ]
        obs.append(
            (
                np.asarray(poses[joints_for(k)] if joints_for else q, float),
                X,
                img,
                K,
                f"pose{k}",
            )
        )
    return obs


def _err(A, B):
    return np.linalg.norm(A[:3, 3] - B[:3, 3]) * 1000, np.degrees(
        np.linalg.norm(Rot.from_matrix(A[:3, :3] @ B[:3, :3].T).as_rotvec())
    )


def _setup():
    rng = np.random.default_rng(0)
    # camera 0.4 m above the board, looking down at it (z axis down), grasp frame in between
    E_true = (
        np.linalg.inv(_fk(np.zeros(6)))
        @ _T([np.pi, 0, 0], [0.30, 0.0, 0.40])
        @ _T([0.02, -0.03, 0.01], [0.004, -0.006, 0.003])
    )
    poses = [rng.uniform(-0.25, 0.25, 6) for _ in range(6)]
    E0 = (
        _T([0.01, 0.02, -0.015], [0.008, -0.005, 0.006]) @ E_true
    )  # a one-shot-like start, ~11 mm / 1.5 deg off
    return E_true, poses, E0


def test_several_poses_with_their_own_joints_recover_the_hand_eye():
    E_true, poses, E0 = _setup()
    E = wm.solve_hand_eye(E0, _observations(E_true, poses), _fk)
    mm, deg = _err(E, E_true)
    assert mm < 0.1 and deg < 0.01
    assert np.median(wm.reprojection(E, _observations(E_true, poses), _fk)) < 0.01


def test_pooling_every_pose_with_the_last_pose_joints_does_not():
    """what the capture-replay did with several poses: all frames, the last pose's joints"""
    E_true, poses, E0 = _setup()
    E = wm.solve_hand_eye(
        E0, _observations(E_true, poses, joints_for=lambda k: len(poses) - 1), _fk
    )
    mm, deg = _err(E, E_true)
    assert mm > 5 or deg > 0.5


def test_full_calibration_keeps_wrists_unless_asked():
    from raiden.calibration import fidex
    from raiden.cli import CalibrateCommand

    assert (
        inspect.signature(fidex.run_fidex_capture_replay)
        .parameters["update_wrists"]
        .default
        is False
    )
    assert CalibrateCommand().update_wrists is False
