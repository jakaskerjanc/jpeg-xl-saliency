from pathlib import Path
import numpy as np
import pytest
from jxl_saliency.orchestrator import reorder_by_saliency, Status, UnsupportedGroupSize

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

def test_single_group_dump_map_still_works(tmp_path):
    src = FIX / "single_group.jxl"
    out = tmp_path / "out.jxl"
    dump = tmp_path / "map.png"
    res = reorder_by_saliency(src, out, model=HotCornerModel(), dump_map=dump)
    assert res.status is Status.NOT_REORDERABLE
    assert dump.exists()
    assert dump.stat().st_size > 0
    from PIL import Image
    img = Image.open(dump)
    img.verify()

def test_unsupported_group_size_mismatch_raises(tmp_path):
    src = FIX / "multigroup_container.jxl"
    out = tmp_path / "out.jxl"
    with pytest.raises(UnsupportedGroupSize) as excinfo:
        reorder_by_saliency(src, out, model=HotCornerModel(), group_size=512)
    msg = str(excinfo.value)
    assert "64" in msg
    assert "16" in msg


def test_timings_recorded_for_reorder(tmp_path):
    from jxl_saliency.orchestrator import STAGES
    timings = {}
    res = reorder_by_saliency(FIX / "multigroup_container.jxl", tmp_path / "out.jxl",
                              model=HotCornerModel(), min_benefit=0.0, timings=timings)
    assert res.status is Status.REORDERED
    assert set(timings) == set(STAGES)
    assert all(v >= 0 for v in timings.values())


def test_timings_early_return(tmp_path):
    timings = {}
    res = reorder_by_saliency(FIX / "single_group.jxl", tmp_path / "out.jxl",
                              model=HotCornerModel(), timings=timings)
    assert res.status is Status.NOT_REORDERABLE
    assert set(timings) == {"read", "num_groups"}


def test_timings_no_benefit_records_write(tmp_path):
    timings = {}
    res = reorder_by_saliency(FIX / "multigroup_container.jxl", tmp_path / "out.jxl",
                              model=HotCornerModel(), min_benefit=1.1, timings=timings)
    assert res.status is Status.NO_BENEFIT
    assert "write" in timings and "reorder" not in timings


def test_timings_default_none_unchanged(tmp_path):
    res = reorder_by_saliency(FIX / "multigroup_container.jxl", tmp_path / "out.jxl",
                              model=HotCornerModel(), min_benefit=0.0)
    assert res.status is Status.REORDERED
