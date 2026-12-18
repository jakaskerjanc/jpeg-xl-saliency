import shutil
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from jxl_saliency.pixels import load_rgb

FIX = Path(__file__).parents[2] / "tests" / "fixtures"

def test_load_png_returns_rgb_uint8(tmp_path):
    p = tmp_path / "src.png"
    Image.fromarray(np.full((40, 60, 3), 128, np.uint8)).save(p)
    rgb, w, h = load_rgb(p)
    assert rgb.dtype == np.uint8
    assert rgb.shape == (40, 60, 3)
    assert (w, h) == (60, 40)

def test_load_rgba_png_drops_alpha(tmp_path):
    p = tmp_path / "a.png"
    Image.fromarray(np.full((10, 10, 4), 200, np.uint8)).save(p)
    rgb, w, h = load_rgb(p)
    assert rgb.shape == (10, 10, 3)

def test_load_jxl_returns_rgb_uint8():
    rgb, w, h = load_rgb(FIX / "multigroup_container.jxl")
    assert rgb.dtype == np.uint8
    assert rgb.shape == (h, w, 3)
    assert w > 256 or h > 256  # multi-group fixture

@pytest.mark.skipif(shutil.which("djxl") is None, reason="needs djxl")
def test_jxl_pixels_match_djxl():
    # pillow_jxl and djxl must agree on what DeepGaze sees (lossy VarDCT fixture).
    import corpus_util as cu
    path = FIX / "multigroup_container.jxl"
    rgb, _, _ = load_rgb(path)
    assert np.array_equal(rgb, cu.decode_pixels(path)[..., :3])
