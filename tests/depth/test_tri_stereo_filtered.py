"""tri_stereo_filtered: the ONNX predictor converts the network's disp_sparse output instead of the dense disparity,
and its holes survive the upsampling (no GPU, no model file: a stub session stands in for onnxruntime)."""

import numpy as np

from raiden.depth import tri_stereo as ts


class _Session:
    """Returns (disparity, disp_sparse, confidence) like the exported model."""

    def __init__(self, dense, sparse):
        self.dense, self.sparse = dense, sparse

    def run(self, _outputs, _feeds):
        h, w = self.dense.shape
        return (
            self.dense.reshape(1, 1, h, w),
            self.sparse.reshape(1, 1, h, w),
            np.ones((1, 1, h // 4, w // 4), np.float32),
        )


def _predictor(dense, sparse, filtered):
    p = ts.TRIStereoOnnxDepthPredictor(variant="c64", filtered=filtered)
    p._session = _Session(dense, sparse)
    p._model_h, p._model_w = dense.shape
    return p


def _pair(h, w):
    img = np.zeros((h, w, 3), np.uint8)
    return img, img


def test_filtered_uses_disp_sparse_and_dense_is_unchanged():
    dense = np.full((8, 16), 20.0, np.float32)
    sparse = dense.copy()
    sparse[2:4, 4:8] = 0.0  # filtered out
    left, right = _pair(8, 16)
    fx, b = 100.0, 0.12
    d_dense = _predictor(dense, sparse, False).predict(left, right, fx, b)
    d_filt = _predictor(dense, sparse, True).predict(left, right, fx, b)
    assert np.allclose(d_dense, fx * b / 20.0)  # dense: every pixel valid
    assert (d_filt[2:4, 4:8] == 0).all()  # filtered: the removed pixels are invalid
    valid = d_filt > 0
    assert valid.sum() == d_filt.size - 8 and np.allclose(d_filt[valid], fx * b / 20.0)


def test_filtered_holes_survive_upsampling():
    dense = np.full((8, 16), 20.0, np.float32)
    sparse = dense.copy()
    sparse[:, 8:] = 0.0  # right half filtered out
    left, right = _pair(16, 32)  # image at 2x the model resolution
    fx, b = 200.0, 0.12  # fx at the image resolution
    d = _predictor(dense, sparse, True).predict(left, right, fx, b)
    assert d.shape == (16, 32)
    assert (d[:, 16:] == 0).all()
    # nearest neighbour: no blended depths at the edge, only the true depth or 0
    true = fx * (16 / 32) * b / 20.0
    assert all(np.isclose(v, 0.0) or np.isclose(v, true) for v in np.unique(d))


def test_is_filtered():
    assert ts.is_filtered("tri_stereo_filtered") and not ts.is_filtered("tri_stereo")


def test_dense_upsampling_does_not_blend_across_edges():
    dense = np.full((8, 16), 20.0, np.float32)
    dense[:, 8:] = 40.0  # an object edge: two depths, nothing in between
    left, right = _pair(16, 32)
    fx, b = 200.0, 0.12
    d = _predictor(dense, dense, False).predict(left, right, fx, b)
    near, far = fx * (16 / 32) * b / 40.0, fx * (16 / 32) * b / 20.0
    assert all(np.isclose(v, near) or np.isclose(v, far) for v in np.unique(d))


def test_every_depth_resize_is_nearest_neighbour():
    """Depth and disparity maps are resized with nearest neighbour only (bilinear / Lanczos blend depths across edges
    and holes into values that exist nowhere): a guard over rd serve and the stereo predictors."""
    import re
    from pathlib import Path

    root = Path(__file__).resolve().parents[2] / "raiden"
    for rel in ("server.py", "depth/tri_stereo.py", "depth/ffs.py"):
        src = (root / rel).read_text()
        calls = re.findall(
            r"cv2\.resize\(\s*(?:depth|disp)\w*\b(?:[^()]|\([^()]*\))*\)", src
        )
        assert calls, rel
        for c in calls:
            assert "INTER_NEAREST" in c, f"{rel}: {c}"
