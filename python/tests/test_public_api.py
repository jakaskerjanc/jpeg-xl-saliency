def test_public_reexports():
    import jxl_saliency

    assert callable(jxl_saliency.reorder)
    assert callable(jxl_saliency.num_hf_groups)
