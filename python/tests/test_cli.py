from pathlib import Path
import numpy as np
import jxl_saliency.cli as cli
from jxl_saliency.orchestrator import UnsupportedGroupSize

FIX = Path(__file__).parents[2] / "tests" / "fixtures"

class HotCornerModel:
    def predict(self, rgb):
        h, w = rgb.shape[:2]
        hm = np.zeros((h, w)); hm[h // 2:, w // 2:] = 1.0
        return hm

def test_reorderable_check_multigroup(capsys):
    rc = cli.main(["--reorderable-check", str(FIX / "multigroup_container.jxl")])
    assert rc == 0
    assert "reorderable" in capsys.readouterr().out

def test_reorderable_check_single_group(capsys):
    rc = cli.main(["--reorderable-check", str(FIX / "single_group.jxl")])
    assert rc == 1
    assert "NOT reorderable" in capsys.readouterr().out

def test_missing_output_is_usage_error():
    assert cli.main([str(FIX / "multigroup_container.jxl")]) == 2

def test_golden_e2e_reorders(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "_make_model", lambda name, device: HotCornerModel())
    out = tmp_path / "out.jxl"
    rc = cli.main([str(FIX / "multigroup_container.jxl"), str(out), "--min-benefit", "0"])
    assert rc == 0
    assert out.exists()
    assert out.read_bytes() != (FIX / "multigroup_container.jxl").read_bytes()

def test_unsupported_group_size_reported_cleanly(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "_make_model", lambda name, device: HotCornerModel())

    def _boom(*args, **kwargs):
        raise UnsupportedGroupSize("boom")

    monkeypatch.setattr(cli, "reorder_by_saliency", _boom)
    out = tmp_path / "out.jxl"
    rc = cli.main([str(FIX / "multigroup_container.jxl"), str(out)])
    assert rc == 1
    assert "boom" in capsys.readouterr().err
