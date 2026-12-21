"""Tests for raiden.tactile.convert, the sensor-type independent part of rd convert.

WHY THIS EXISTS: each lowdim frame gets the tactile frame that was current when
the camera frame was taken. Taking a later tactile frame would leak the future
into training data; a wrong age or a missing key would break policies that read
tactile. Episodes recorded before sensor types existed must still load as OpenTac.

Run with::

    uv run pytest tests/tactile/test_convert.py
"""

import numpy as np

from raiden.tactile import convert

MS = 1_000_000


def take(times_ms, n_taxels=3):
    t = np.asarray(times_ms, dtype=np.int64) * MS
    raw = np.arange(len(t) * n_taxels).reshape(len(t), n_taxels)
    return {"t_ns": t, "raw": raw, "zeroed": raw - 1, "shear": None}


def test_each_camera_frame_gets_the_latest_earlier_tactile_frame():
    takes = {"a": take([0, 10, 20, 30])}
    ref = np.array([5, 10, 29, 100], dtype=np.float64) * MS
    a = convert.align_tactile(takes, ref)["a"]
    assert [int(r[0]) for r in a["raw"]] == [0, 3, 6, 9]  # frames 0, 1, 2, 3
    np.testing.assert_allclose(a["age_ms"], [5, 0, 9, 70])


def test_camera_frames_before_the_first_tactile_frame_have_negative_age():
    a = convert.align_tactile({"a": take([10, 20])}, np.array([0.0]))["a"]
    assert a["age_ms"][0] == -10


def test_frame_fields_keys_and_missing_shear():
    aligned = convert.align_tactile({"a": take([0, 10])}, np.array([10.0 * MS]))
    fields = convert.frame_fields(aligned, 0)
    assert set(fields) == {
        "tactile",
        "tactile_zeroed",
        "tactile_shear",
        "tactile_age_ms",
    }
    np.testing.assert_array_equal(fields["tactile"]["a"], [3, 4, 5])
    np.testing.assert_array_equal(fields["tactile_zeroed"]["a"], [2, 3, 4])
    assert fields["tactile_shear"] == {}  # this sensor has no shear
    assert fields["tactile_age_ms"]["a"] == 0.0


def test_episode_without_tactile_loads_nothing(tmp_path):
    assert convert.load_takes(tmp_path, {}) == {}


def test_episodes_recorded_before_types_are_opentac():
    assert convert.episode_type({}) == "opentac"
    assert convert.episode_type({"tactile": {"sensors": {}}}) == "opentac"
    assert convert.episode_type({"tactile": {"type": "other"}}) == "other"
