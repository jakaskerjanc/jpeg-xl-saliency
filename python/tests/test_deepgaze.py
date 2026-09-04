import numpy as np
import pytest


def test_downscale_caps_longest_side():
    # _downscale is a plain staticmethod (no model load), so this runs without
    # the deepgaze extra. Guards the OOM-avoidance fix: a large image must be
    # shrunk so the longest side <= _MAX_SIDE before inference.
    from jxl_saliency.models.deepgaze import DeepGazeIIE, _MAX_SIDE

    big = np.zeros((3000, 1500, 3), dtype=np.uint8)
    out = DeepGazeIIE._downscale(big)
    assert max(out.shape[:2]) == _MAX_SIDE
    assert out.dtype == np.uint8
    # aspect ratio preserved (2:1 tall)
    assert out.shape[0] == 2 * out.shape[1]

    small = np.zeros((256, 256, 3), dtype=np.uint8)
    assert DeepGazeIIE._downscale(small) is small  # untouched below the cap


torch = pytest.importorskip("torch")
pytest.importorskip("deepgaze_pytorch")


def test_predict_returns_finite_2d_map():
    from jxl_saliency.models.deepgaze import DeepGazeIIE
    model = DeepGazeIIE(device="cpu")
    rgb = (np.random.default_rng(0).random((256, 256, 3)) * 255).astype(np.uint8)
    hm = model.predict(rgb)
    assert hm.shape == (256, 256)
    assert np.isfinite(hm).all()
