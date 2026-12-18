import shutil
from pathlib import Path
import numpy as np
import pytest
from jxl_saliency import bench

FIX = Path(__file__).parents[2] / "tests" / "fixtures"

def test_edge_energy_flat_is_zero():
    assert bench.edge_energy(np.full((10, 10), 5.0)) == 0.0

def test_edge_energy_detects_an_edge():
    g = np.zeros((10, 10)); g[:, 5:] = 1.0
    assert bench.edge_energy(g) > 0.0

def test_decode_partial_missing_binary_returns_none():
    assert bench._decode_partial(b"whatever", djxl="definitely_not_a_real_binary_xyz") is None

def test_bytes_until_sharp_missing_binary_raises_runtime_error():
    with pytest.raises(RuntimeError, match="djxl"):
        bench.bytes_until_sharp(b"x", (0, 0, 1, 1), djxl="definitely_not_a_real_binary_xyz")

@pytest.mark.skipif(shutil.which("djxl") is None, reason="needs libjxl >=0.13 djxl")
def test_reorder_reaches_sharp_no_later_than_original(tmp_path):
    import numpy as np
    from jxl_saliency.orchestrator import reorder_by_saliency, Status

    class HotCornerModel:
        def predict(self, rgb):
            h, w = rgb.shape[:2]
            hm = np.zeros((h, w)); hm[h // 2:, w // 2:] = 1.0
            return hm

    src = FIX / "multigroup_container.jxl"
    out = tmp_path / "out.jxl"
    res = reorder_by_saliency(src, out, model=HotCornerModel(), min_benefit=0.0)
    assert res.status is Status.REORDERED

    orig = src.read_bytes()
    full = bench._decode_partial(orig)
    if full is None:
        pytest.skip("djxl cannot partial-decode this fixture")
    h, w = full.shape
    region = (w // 2, h // 2, w, h)  # the salient bottom-right quadrant
    f_orig = bench.bytes_until_sharp(orig, region)
    f_reord = bench.bytes_until_sharp(out.read_bytes(), region)
    assert f_reord <= f_orig + 0.05
