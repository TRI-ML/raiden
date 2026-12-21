"""Encoder zero offsets carried by a wrist hand-eye: the wrist camera pose is FK(q + dq) · E instead of FK(q) · E.

A wrist calibration fitted over a route of arm poses (station-calib, 2026-11-23) can solve the hand-eye E together
with zero offsets dq for joints 1-5. Joint 6's offset is a roll about the flange and cannot be told apart from a roll
of E, so it is held at 0. E and dq form one fit. On taro's right wrist the route fit reprojects the own-board corners
3-6 px with dq, against 14.7 px for the previous file, and the same E without dq is worse than the previous file. So
dq is stored inside the camera's ``hand_eye_calibration`` record, next to the E it was fitted with::

    "hand_eye_calibration": {
        "success": true,
        "rotation_matrix": [...], "translation_vector": [...],  # E: camera in <arm>_grasp_site
        "reference_frame": "right_grasp_site",
        "frame": "i2rt_base_bottom", "frame_check": "...",      # base_frame.stamp()
        "joint_offsets_rad": [dq1, dq2, dq3, dq4, dq5, 0.0],    # added to the measured arm joints before FK
        "fk_model": "i2rt_yam_linear_4310",                     # the chain E and dq were fitted with
        "joint_offsets_check": "..."                             # digest of E and dq, see set_joint_offsets
    }

Only the wrist camera pose uses dq. Recorded and commanded joints, the EE-pose proprio and actions computed from them,
IK, and the arm meshes and contours the viewers draw all stay at the measured q.

How a record is read (``hand_eye_joint_offsets``):

* neither ``joint_offsets_rad`` nor ``fk_model``: None, so the pose is FK(q) · E exactly as before;
* ``fk_model`` other than the chain the caller computes FK with (Raiden's, ``RAIDEN_FK_MODEL``): ValueError. A hand-eye
  fitted on another chain, such as raiden-sim's ``yam_pro_finray``, does not hold for Raiden's FK, with or without dq;
* ``joint_offsets_rad`` without ``fk_model``: ValueError;
* ``joint_offsets_check`` present but not matching the record's E and dq: something rewrote E in place without knowing
  about dq, so that E was fitted without dq. The offsets are ignored, with a warning. A record without the check
  (written by hand) is used as it is.

Every writer in this repo replaces the whole ``hand_eye_calibration`` record (fidex, the ChArUco runner,
``wrist_multipose --write``; ``migrate --wrist`` copies it whole), so a re-fit without offsets drops the old dq along
with the old E. ``base_frame.stamp`` digests only E (``frame_check``) and leaves the keys here alone;
``base_frame.to_runtime`` copies them, and when it re-derives a legacy-frame hand-eye it uses FK(q + dq) at the
capture pose and re-seals ``joint_offsets_check``.
"""

from __future__ import annotations

import warnings
from typing import Optional

import numpy as np

from raiden.calibration.base_frame import _digest

RAIDEN_FK_MODEL = "i2rt_yam_linear_4310"  # i2rt yam.xml + linear_4310 gripper, grasp_site (raiden._xml_paths)
YAM_PRO_FINRAY_FK_MODEL = (
    "raiden_sim_yam_pro_finray"  # raiden-sim's yam_pro_finray chain
)
OFFSETS = "joint_offsets_rad"
FK_MODEL = "fk_model"
CHECK = "joint_offsets_check"

N_ARM_JOINTS = 6


def _check(he: dict, dq: np.ndarray) -> str:
    return _digest([he["rotation_matrix"], he["translation_vector"], dq])


def _as_offsets(values, where: str) -> np.ndarray:
    dq = np.asarray(values, dtype=np.float64).reshape(-1)
    if dq.shape != (N_ARM_JOINTS,) or not np.all(np.isfinite(dq)):
        raise ValueError(
            f"{where}: {OFFSETS} must be {N_ARM_JOINTS} finite numbers (radians, joints 1-6), got {values!r}"
        )
    return dq


def hand_eye_joint_offsets(
    he: Optional[dict], camera: str = "", fk_model: str = RAIDEN_FK_MODEL
) -> Optional[np.ndarray]:
    """(6,) zero offsets to add to the arm joints before the FK of this wrist hand-eye, or None for FK(q) as before.

    ``fk_model`` is the chain the caller computes FK with. Raises ValueError for a record fitted on another chain or
    a malformed ``joint_offsets_rad``; see the module docstring for the rules."""
    if not he:
        return None
    model, raw = he.get(FK_MODEL), he.get(OFFSETS)
    if model is None and raw is None:
        return None
    where = f"{camera} hand_eye_calibration" if camera else "hand_eye_calibration"
    if model is None:
        raise ValueError(
            f"{where}: {OFFSETS} without {FK_MODEL}; say which chain the fit used ({RAIDEN_FK_MODEL!r} for Raiden's)"
        )
    if model != fk_model:
        raise ValueError(
            f"{where} was fitted on {FK_MODEL}={model!r}, but this FK is {fk_model!r}; that hand-eye "
            f"(and its joint offsets) does not hold for this chain. Use a wrist fit made with {fk_model!r}."
        )
    if raw is None:
        return None
    dq = _as_offsets(raw, where)
    if CHECK in he and he[CHECK] != _check(he, dq):
        warnings.warn(
            f"{where}: {CHECK} does not match the hand-eye, so it was rewritten without its joint offsets; "
            "using FK(q) · E",
            stacklevel=2,
        )
        return None
    return dq


def set_joint_offsets(he: dict, dq, fk_model: str = RAIDEN_FK_MODEL) -> dict:
    """Attach a fit's zero offsets to the hand-eye record holding the E fitted with them; in place, returns ``he``.

    ``dq`` in radians, for joints 1-5 (joint 6 = 0) or 1-6. Set E first: the check digests E and dq together."""
    v = np.asarray(dq, dtype=np.float64).reshape(-1)
    if v.size not in (N_ARM_JOINTS - 1, N_ARM_JOINTS):
        raise ValueError(f"dq: expected 5 or 6 joint offsets, got {v.size}")
    full = np.zeros(N_ARM_JOINTS)
    full[: v.size] = v
    full = _as_offsets(full, "dq")
    he[OFFSETS] = full.tolist()
    he[FK_MODEL] = fk_model
    he[CHECK] = _check(he, full)
    return he


def reseal(he: dict) -> None:
    """Re-digest ``joint_offsets_check`` after E was changed on purpose by code that knows about dq (to_runtime)."""
    if OFFSETS in he:
        he[CHECK] = _check(he, _as_offsets(he[OFFSETS], "hand_eye_calibration"))


def offset_joints(q: np.ndarray, dq: Optional[np.ndarray]) -> np.ndarray:
    """``q`` with ``dq`` added to the six arm joints (``q`` may carry the gripper after them; leading axes are frames).

    Returns ``q`` itself when ``dq`` is None, else a float64 copy; ``q`` is never modified."""
    if dq is None:
        return q
    out = np.array(q, dtype=np.float64, copy=True)
    out[..., :N_ARM_JOINTS] += dq
    return out
