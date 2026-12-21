"""TRI Stereo weights: a Git LFS pointer is not a model, RAIDEN_TRI_STEREO_DIR is searched
first, and the error says what to do in a clone and in an install."""

import os
import subprocess
import sys

from raiden.depth import tri_stereo as ts

POINTER = b"version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 123\n"


def test_lfs_pointer_counts_as_missing(tmp_path, monkeypatch):
    (tmp_path / "stereo_c64.onnx").write_bytes(POINTER)
    monkeypatch.setattr(ts, "_SEARCH_DIRS", [tmp_path])
    assert not ts.TRIStereoOnnxDepthPredictor.model_available("c64")


def test_a_real_file_resolves(tmp_path, monkeypatch):
    (tmp_path / "stereo_c64.onnx").write_bytes(b"\x08\x07onnx-bytes")
    monkeypatch.setattr(ts, "_SEARCH_DIRS", [tmp_path])
    assert ts.TRIStereoOnnxDepthPredictor.model_available("c64")
    assert ts._resolve_checkpoint("c64", "onnx") == tmp_path / "stereo_c64.onnx"


def test_env_dir_is_searched_first(tmp_path):
    code = "from raiden.depth import tri_stereo as ts; print(ts._SEARCH_DIRS[0])"
    env = {**os.environ, "RAIDEN_TRI_STEREO_DIR": str(tmp_path)}
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    ).stdout.strip()
    assert out == str(tmp_path)


def test_message_covers_a_clone_and_an_install():
    msg = ts.missing_weights_message("c64")
    assert "git lfs pull" in msg
    assert "stereo_c64.onnx" in msg and "stereo_c64.onnx.data" in msg
    assert "raiden[tri-stereo]" in msg and "RAIDEN_TRI_STEREO_DIR" in msg
