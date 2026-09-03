import numpy as np
from jxl_saliency.saliency import rank_groups

def test_hot_bottom_right_group_ranks_first():
    # 512x512 @ 256 -> 2x2 groups, indices [0=TL,1=TR,2=BL,3=BR]
    hm = np.zeros((512, 512))
    hm[256:, 256:] = 1.0  # bottom-right
    order = rank_groups(hm, 512, 512, group_size=256)
    assert order[0] == 3
    assert sorted(order) == [0, 1, 2, 3]

def test_low_res_heatmap_is_resampled():
    # 4x4 heatmap, hot top-left cell, mapped over a 512x512 image
    hm = np.zeros((4, 4))
    hm[0, 0] = 1.0
    order = rank_groups(hm, 512, 512, group_size=256)
    assert order[0] == 0  # top-left group

def test_uniform_heatmap_keeps_natural_order():
    hm = np.ones((512, 512))
    assert rank_groups(hm, 512, 512, 256) == [0, 1, 2, 3]

def test_non_2d_heatmap_raises():
    import pytest
    with pytest.raises(ValueError):
        rank_groups(np.zeros((4, 4, 3)), 512, 512, 256)
