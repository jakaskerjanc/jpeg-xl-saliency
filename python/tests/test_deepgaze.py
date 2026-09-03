import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("deepgaze_pytorch")


def test_predict_returns_finite_2d_map():
    from jxl_saliency.models.deepgaze import DeepGazeIIE
    model = DeepGazeIIE(device="cpu")
    rgb = (np.random.default_rng(0).random((256, 256, 3)) * 255).astype(np.uint8)
    hm = model.predict(rgb)
    assert hm.shape == (256, 256)
    assert np.isfinite(hm).all()
