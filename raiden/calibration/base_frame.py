"""Which arm-base frame a calibration file's poses are expressed in, and the conversion between the two.

Raiden's forward kinematics (i2rt ``yam.xml`` + ``linear_4310``, ``raiden._xml_paths``) and raiden-sim's
``yam_pro_finray`` put each arm's base frame at the BOTTOM of the base housing. The fidex board calibration solves in
the frame of the YAM model it was written against (exo_redo's MuJoCo-Menagerie copy, base mesh ``model2.stl``), whose
base frame sits 10.0 mm HIGHER: its base mesh spans z = -10.0 ... +63.1 mm, i2rt's spans 0 ... +73.1 mm, same part.
The board offsets (``raiden.calibration.boards``) are written in that frame and are right for it, so every pose the
fidex solve produces is in the calibration-model frame. (``LEGACY``'s value names that model; it is stored in the
calibration files, so it stays.)

Files written before this module have no ``base_frame`` key and are in the calibration-model frame
(``LEGACY``). ``to_runtime`` converts a whole calibration dict (static cameras, bimanual transform, wrist hand-eyes)
into the frame Raiden's FK uses (``RUNTIME``); it is idempotent, so readers can call it unconditionally.

Measured on taro, yukon and russet (2026-11-08, stereo depth of the ego camera against the arms): through the
legacy files the runtime-model arms sit 6-11 mm too high; after ``to_runtime`` they sit within about 1-3 mm.

Code that predates this module still runs on the stations (other checkouts' autocal, older ``rd`` installs). It merges
legacy-frame poses into an existing file and keeps the file's top-level keys, so a file-level ``base_frame`` label alone
would vouch for poses it no longer describes. Files written here are therefore stamped per record: every pose that
depends on the base frame (static extrinsics, wrist hand-eyes, the bimanual transform) carries ``frame`` and
``frame_check`` (a digest of its own numbers), and the file carries ``base_frame_stamped``. In a stamped file, a record
whose stamp is missing or no longer matches its numbers was written by code that doesn't know the frame, and is read as
legacy. Files from before the stamps follow their ``base_frame`` label.
"""

from __future__ import annotations

import copy
import hashlib
import warnings
from typing import Callable, Optional

import numpy as np

LEGACY = "exo_redo_yam_fidex"  # base origin 10.0 mm above the housing bottom
RUNTIME = "i2rt_base_bottom"  # base origin at the housing bottom (i2rt yam / yam_pro, Raiden FK)
LEGACY_TO_RUNTIME_Z_M = 0.0100

_S = np.eye(4)
_S[2, 3] = LEGACY_TO_RUNTIME_Z_M  # p_runtime = p_legacy + (0, 0, 10 mm)
LEGACY_TO_RUNTIME = _S
RUNTIME_TO_LEGACY = np.linalg.inv(_S)


STAMPED = "base_frame_stamped"


def frame_of(cal: dict) -> str:
    """The file-level label (see ``record_frame`` for the frame of one pose)."""
    return cal.get("base_frame", LEGACY)


def _digest(values) -> str:
    parts = (
        values
        if isinstance(values, (list, tuple)) and values and not np.isscalar(values[0])
        else [values]
    )
    flat = np.concatenate([np.asarray(v, dtype=np.float64).ravel() for v in parts])
    a = np.round(flat, 9) + 0.0  # + 0.0: -0.0 -> 0.0
    return hashlib.sha1(a.tobytes()).hexdigest()[:16]


def _numbers(rec: dict):
    return [rec["rotation_matrix"], rec["translation_vector"]]


def record_frame(cal: dict, rec: dict, numbers) -> str:
    """Frame of one pose record: its own verified stamp; unstamped in a stamped file = legacy; else the file label."""
    if "frame" in rec:
        ok = rec["frame"] == RUNTIME and rec.get("frame_check") == _digest(numbers)
        return RUNTIME if ok else LEGACY
    if cal.get(STAMPED):
        return LEGACY
    return frame_of(cal)


def _static_records(cal: dict):
    for name, c in cal.get("cameras", {}).items():
        ext = c.get("extrinsics")
        if (
            ext
            and "rotation_matrix" in ext
            and c.get("type") != "wrist_one_shot"
            and "hand_eye_calibration" not in c
        ):
            yield name, ext


def _all_runtime(cal: dict) -> bool:
    """every base-frame-dependent pose verifiably RUNTIME (a stamped file nobody else has written into)"""
    if not cal.get(STAMPED):
        return False
    recs = [ext for _, ext in _static_records(cal)]
    recs += [
        c["hand_eye_calibration"]
        for c in cal.get("cameras", {}).values()
        if "rotation_matrix" in (c.get("hand_eye_calibration") or {})
    ]
    ok = all(record_frame(cal, r, _numbers(r)) == RUNTIME for r in recs)
    bt = cal.get("bimanual_transform") or {}
    if bt.get("right_base_to_left_base") is not None:
        ok = ok and record_frame(cal, bt, bt["right_base_to_left_base"]) == RUNTIME
    return ok


def stamp(cal: dict) -> dict:
    """Mark every base-frame-dependent pose in ``cal`` (already in RUNTIME) as such; in place, returns ``cal``.

    ``frame_check`` digests only a record's ``rotation_matrix`` and ``translation_vector``; any other key in it (e.g. a
    wrist hand-eye's ``joint_offsets_rad`` / ``fk_model`` / ``joint_offsets_check``) is left as it is."""
    for _, ext in _static_records(cal):
        ext.update(frame=RUNTIME, frame_check=_digest(_numbers(ext)))
    for c in cal.get("cameras", {}).values():
        for key in ("hand_eye_calibration", "extrinsics"):
            rec = c.get(key)
            if "hand_eye_calibration" in c and rec and "rotation_matrix" in rec:
                rec.update(frame=RUNTIME, frame_check=_digest(_numbers(rec)))
    bt = cal.get("bimanual_transform")
    if bt and bt.get("right_base_to_left_base") is not None:
        bt.update(frame=RUNTIME, frame_check=_digest(bt["right_base_to_left_base"]))
    cal["base_frame"] = RUNTIME
    cal[STAMPED] = True
    return cal


def _T(rec: dict) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = np.asarray(rec["rotation_matrix"], dtype=np.float64)
    T[:3, 3] = np.asarray(rec["translation_vector"], dtype=np.float64).reshape(3)
    return T


def _put(rec: dict, T: np.ndarray) -> None:
    rec["rotation_matrix"] = T[:3, :3].tolist()
    rec["translation_vector"] = T[:3, 3].tolist()


def _default_fk() -> Callable[[np.ndarray], np.ndarray]:
    from i2rt.robots.kinematics import Kinematics
    from raiden._xml_paths import get_yam_4310_linear_xml_path

    kin = Kinematics(get_yam_4310_linear_xml_path(), site_name="grasp_site")

    def fk(q7: np.ndarray) -> np.ndarray:
        q = np.zeros(8)
        q[:6] = np.asarray(q7, dtype=np.float64)[:6]
        return np.asarray(kin.fk(q), dtype=np.float64)

    return fk


def _conversion_offsets(he: dict, name: str) -> Optional[np.ndarray]:
    """the hand-eye's joint offsets when they are Raiden-chain ones that hold for its E, else None. Never raises: the
    readers that compute camera poses report a wrong chain or a malformed record themselves."""
    from raiden.calibration import joint_offsets as jo

    if he.get(jo.FK_MODEL) != jo.RAIDEN_FK_MODEL:
        return None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return jo.hand_eye_joint_offsets(he, name)
    except ValueError:
        return None


def to_runtime(
    cal: dict, fk: Optional[Callable[[np.ndarray], np.ndarray]] = None
) -> dict:
    """A copy of ``cal`` with every pose in the RUNTIME base frame (no-op if it already is).

    * static cameras (``cameras.<name>.extrinsics``, camera in ``left_arm_base``): raised 10.0 mm
    * ``bimanual_transform``: conjugated (changes it by < 0.2 mm on the three stations)
    * wrist hand-eyes (``hand_eye_calibration``, camera in ``<arm>_grasp_site``): the one-shot solve
      (fidex ``_fk_base_to_ee``) combined a calibration-frame board pose with runtime FK at
      ``capture_joint_state``; re-deriving it from the same capture with the board pose raised gives
      ``G^-1 @ S @ G @ E``. Needs ``fk`` (default: Raiden's i2rt kinematics) and the capture joints.
      A hand-eye carrying joint offsets (``joint_offsets.py``) uses ``G = FK(q + dq)`` and keeps its offsets.

    Keys it does not know are copied unchanged.
    """
    if _all_runtime(cal):
        return cal
    out = copy.deepcopy(cal)
    converted = []
    for name, ext in _static_records(out):
        if record_frame(cal, ext, _numbers(ext)) == LEGACY:
            _put(ext, LEGACY_TO_RUNTIME @ _T(ext))
            converted.append(name)
    for name, c in out.get("cameras", {}).items():
        he = c.get("hand_eye_calibration")
        q = c.get("capture_joint_state")
        if he and "rotation_matrix" in he and q is not None:
            if record_frame(cal, he, _numbers(he)) == LEGACY:
                from raiden.calibration import joint_offsets as jo

                fk = fk or _default_fk()
                dq = _conversion_offsets(he, name)
                G = fk(jo.offset_joints(np.asarray(q, dtype=np.float64), dq))
                E = np.linalg.inv(G) @ LEGACY_TO_RUNTIME @ G @ _T(he)
                _put(he, E)
                if dq is not None:
                    jo.reseal(he)  # E changed on purpose, still paired with the same dq
                if c.get("extrinsics") and "rotation_matrix" in c["extrinsics"]:
                    _put(
                        c["extrinsics"], E
                    )  # fidex writes the same pose under both keys
                converted.append(name)
    bt = out.get("bimanual_transform", {})
    if bt.get("right_base_to_left_base") is not None:
        if record_frame(cal, bt, bt["right_base_to_left_base"]) == LEGACY:
            T_rl = np.linalg.inv(
                np.asarray(bt["right_base_to_left_base"], dtype=np.float64)
            )  # right base in left
            T_rl = LEGACY_TO_RUNTIME @ T_rl @ RUNTIME_TO_LEGACY
            bt["right_base_to_left_base"] = np.linalg.inv(T_rl).tolist()
            if "translation_m_right_base_in_left_base" in bt:
                bt["translation_m_right_base_in_left_base"] = T_rl[:3, 3].tolist()
            converted.append("bimanual_transform")
    if converted:
        out.setdefault("base_frame_history", []).append(
            {
                "from": LEGACY,
                "to": RUNTIME,
                "z_m": LEGACY_TO_RUNTIME_Z_M,
                "records": converted,
                "by": "raiden.calibration.base_frame.to_runtime",
            }
        )
    return stamp(out)


def camera_in_left(cal: dict, name: str, frame: str = RUNTIME) -> Optional[np.ndarray]:
    """Static camera pose in ``left_arm_base`` in the requested frame (board overlays want LEGACY)."""
    ext = cal.get("cameras", {}).get(name, {}).get("extrinsics", {})
    if "rotation_matrix" not in ext:
        return None
    T = _T(ext)
    have = record_frame(cal, ext, _numbers(ext))
    if have == frame:
        return T
    return (LEGACY_TO_RUNTIME if frame == RUNTIME else RUNTIME_TO_LEGACY) @ T


def right_in_left(cal: dict, frame: str = RUNTIME) -> Optional[np.ndarray]:
    """Right arm base in the left arm base, in the requested frame."""
    bt = cal.get("bimanual_transform", {}).get("right_base_to_left_base")
    if bt is None:
        return None
    T = np.linalg.inv(np.asarray(bt, dtype=np.float64))
    have = record_frame(cal, cal["bimanual_transform"], bt)
    if have == frame:
        return T
    S = LEGACY_TO_RUNTIME if frame == RUNTIME else RUNTIME_TO_LEGACY
    return S @ T @ np.linalg.inv(S)
