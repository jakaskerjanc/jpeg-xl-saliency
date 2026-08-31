def test_module_imports_and_reports_version():
    from jxl_saliency import _reorder
    assert isinstance(_reorder.version(), str)
    assert _reorder.version()  # non-empty
