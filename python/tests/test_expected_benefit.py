from jxl_saliency.saliency import expected_benefit

def test_salient_groups_late_high_benefit():
    order = list(range(99, -1, -1))          # most salient = index 99, 98, ...
    assert expected_benefit(order, 100, top_k=8) > 0.9

def test_salient_groups_early_low_benefit():
    order = list(range(100))                  # most salient = index 0, 1, ...
    assert expected_benefit(order, 100, top_k=8) < 0.1

def test_single_group_zero_benefit():
    assert expected_benefit([0], 1) == 0.0

def test_top_k_clamped_to_num_groups():
    assert expected_benefit([1, 0], 2, top_k=8) == 0.5  # mean(1,0)/(2-1)
