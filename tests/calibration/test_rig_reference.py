"""The camera-placement reference is per rig: never read from the repo, blessed on first calibration."""

import json

from raiden import _config


def _point_rig_dirs(monkeypatch, tmp_path):
    user, repo = tmp_path / "user", tmp_path / "repo"
    repo.mkdir()
    monkeypatch.setattr(_config, "USER_RIG_CONFIG_DIR", user)
    monkeypatch.setattr(_config, "RIG_CONFIG_DIR", repo)
    return user, repo


def test_reference_never_falls_back_to_repo(monkeypatch, tmp_path):
    user, repo = _point_rig_dirs(monkeypatch, tmp_path)
    (repo / _config.CALIBRATION_REFERENCE).write_text("{}")
    path = _config.rig_file(_config.CALIBRATION_REFERENCE)
    assert path == str(user / _config.CALIBRATION_REFERENCE)


def test_user_reference_is_used(monkeypatch, tmp_path):
    user, _ = _point_rig_dirs(monkeypatch, tmp_path)
    user.mkdir()
    (user / _config.CALIBRATION_REFERENCE).write_text("{}")
    assert _config.rig_file(_config.CALIBRATION_REFERENCE) == str(
        user / _config.CALIBRATION_REFERENCE
    )


def test_other_rig_files_keep_repo_default(monkeypatch, tmp_path):
    _, repo = _point_rig_dirs(monkeypatch, tmp_path)
    (repo / _config.FIDEX_CALIBRATION_POSES).write_text("{}")
    assert _config.rig_file(_config.FIDEX_CALIBRATION_POSES) == str(
        repo / _config.FIDEX_CALIBRATION_POSES
    )


def test_first_calibration_blesses_reference(monkeypatch, tmp_path):
    from raiden.calibration.fidex import check_reference_divergence

    user, _ = _point_rig_dirs(monkeypatch, tmp_path)
    cal = tmp_path / "calibration_results.json"
    cal.write_text(json.dumps({"cameras": {}}))
    ref = _config.rig_file(_config.CALIBRATION_REFERENCE)
    assert check_reference_divergence(str(cal), ref) == []
    assert (user / _config.CALIBRATION_REFERENCE).read_text() == cal.read_text()
