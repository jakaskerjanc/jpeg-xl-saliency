import sys

import numpy as np
import pytest
from PIL import Image
from jxl_saliency.pixels import load_rgb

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

def test_missing_djxl_raises_actionable_runtime_error(tmp_path, monkeypatch):
    # Force the subprocess fallback path even though pillow_jxl is installed here.
    monkeypatch.setitem(sys.modules, "pillow_jxl", None)
    monkeypatch.setenv("DJXL", "definitely_not_a_real_binary_xyz")
    p = tmp_path / "src.jxl"
    p.write_bytes(b"not a real jxl file")
    with pytest.raises(RuntimeError, match="install"):
        load_rgb(p)
