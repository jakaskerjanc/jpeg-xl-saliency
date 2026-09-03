from pathlib import Path
import numpy as np
import pytest
from jxl_saliency.orchestrator import reorder_by_saliency, Status

FIX = Path(__file__).parents[2] / "tests" / "fixtures"

class HotCornerModel:
    """Fake SaliencyModel: bottom-right quadrant is salient (a late-scan region)."""
    def predict(self, rgb):
        h, w = rgb.shape[:2]
        hm = np.zeros((h, w))
        hm[h // 2:, w // 2:] = 1.0
        return hm

def test_reorders_and_writes_different_bytes(tmp_path):
    src = FIX / "multigroup_container.jxl"
    out = tmp_path / "out.jxl"
    res = reorder_by_saliency(src, out, model=HotCornerModel(), min_benefit=0.0)
    assert res.status is Status.REORDERED
    assert res.num_groups > 1
    assert out.read_bytes() != src.read_bytes()

def test_no_benefit_copies_through(tmp_path):
    src = FIX / "multigroup_container.jxl"
    out = tmp_path / "out.jxl"
    # Force the guard to trip by demanding an impossibly high benefit.
    res = reorder_by_saliency(src, out, model=HotCornerModel(), min_benefit=1.1)
    assert res.status is Status.NO_BENEFIT
    assert out.read_bytes() == src.read_bytes()

def test_single_group_not_reorderable(tmp_path):
    src = FIX / "single_group.jxl"
    out = tmp_path / "out.jxl"
    res = reorder_by_saliency(src, out, model=HotCornerModel())
    assert res.status is Status.NOT_REORDERABLE
