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


# ---- folder mode -------------------------------------------------------------
import re
import shutil

import pytest

from jxl_saliency import batch


class _Counter:
    def __init__(self):
        self.n = 0


@pytest.fixture
def counted_model(monkeypatch):
    c = _Counter()

    def make(name, device):
        c.n += 1
        return HotCornerModel()

    monkeypatch.setattr(cli, "_make_model", make)
    return c


def _folder(tmp_path, *names):
    d = tmp_path / "in"
    d.mkdir()
    src = {"multi": FIX / "multigroup_container.jxl", "single": FIX / "single_group.jxl"}
    for i, n in enumerate(names):
        if n == "corrupt":
            (d / f"{i}-corrupt.jxl").write_bytes(b"\x00garbage")
        else:
            shutil.copy(src[n], d / f"{i}-{n}.jxl")
    return d


def test_folder_mode_mixed(tmp_path, counted_model):
    d = _folder(tmp_path, "multi", "single", "corrupt")
    out = tmp_path / "out"
    assert cli.main([str(d), str(out), "--min-benefit", "0"]) == 0
    assert sorted(p.name for p in out.iterdir()) == sorted(p.name for p in d.iterdir())
    assert counted_model.n == 1


def test_folder_mode_summary_line(tmp_path, counted_model, capsys):
    d = _folder(tmp_path, "multi", "single")
    assert cli.main([str(d), str(tmp_path / "out"), "--min-benefit", "0"]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert re.match(r"^done: 2 files — 1 reordered, 1 copied, 0 failed "
                    r"\(\d+\.\d s, model load \d+\.\d s\)$", lines[-1]), lines[-1]
    assert any(l.endswith(": not reorderable, copied unchanged") for l in lines)
    assert any(re.search(r": reordered 64 groups \(benefit \d\.\d\d\)$", l) for l in lines)


def test_folder_mode_error_exit_1(tmp_path, counted_model, monkeypatch, capsys):
    d = _folder(tmp_path, "multi", "single")
    real = batch.reorder_by_saliency

    def flaky(p, *a, **kw):
        if "multi" in str(p):
            raise RuntimeError("boom")
        return real(p, *a, **kw)

    monkeypatch.setattr(batch, "reorder_by_saliency", flaky)
    assert cli.main([str(d), str(tmp_path / "out")]) == 1
    out = capsys.readouterr().out
    assert "ERROR boom" in out
    assert ", 1 failed (" in out


def test_folder_same_dir_is_usage_error(tmp_path, counted_model):
    d = _folder(tmp_path, "multi")
    assert cli.main([str(d), str(d)]) == 2


def test_folder_output_is_existing_file(tmp_path, counted_model):
    d = _folder(tmp_path, "multi")
    f = tmp_path / "x.jxl"
    f.write_bytes(b"keep")
    assert cli.main([str(d), str(f)]) == 2
    assert f.read_bytes() == b"keep"


def test_file_input_dir_output_is_usage_error(tmp_path, counted_model):
    out = tmp_path / "outdir"
    out.mkdir()
    assert cli.main([str(FIX / "multigroup_container.jxl"), str(out)]) == 2


def test_folder_missing_output_is_usage_error(tmp_path, counted_model):
    assert cli.main([str(_folder(tmp_path, "multi"))]) == 2


def test_folder_empty(tmp_path, counted_model, capsys):
    d = tmp_path / "in"
    d.mkdir()
    assert cli.main([str(d), str(tmp_path / "out")]) == 0
    assert "no .jxl files in" in capsys.readouterr().out


def test_folder_dump_map_is_dir(tmp_path, counted_model):
    d = _folder(tmp_path, "multi")
    maps = tmp_path / "maps"
    assert cli.main([str(d), str(tmp_path / "out"), "--dump-map", str(maps), "--min-benefit", "0"]) == 0
    assert (maps / "0-multi.png").exists()


def test_folder_reorderable_check(tmp_path, capsys):
    d = _folder(tmp_path, "multi", "single")
    assert cli.main(["--reorderable-check", str(d)]) == 0
    assert "1 of 2 reorderable" in capsys.readouterr().out
    only_single = tmp_path / "s"
    only_single.mkdir()
    shutil.copy(FIX / "single_group.jxl", only_single / "s.jxl")
    assert cli.main(["--reorderable-check", str(only_single)]) == 1


def test_folder_mode_unsupported_group_size_is_copied(tmp_path, counted_model, monkeypatch, capsys):
    d = _folder(tmp_path, "multi")

    def unsupported(p, *a, **kw):
        raise UnsupportedGroupSize("only 256px groups")

    monkeypatch.setattr(batch, "reorder_by_saliency", unsupported)
    assert cli.main([str(d), str(tmp_path / "out")]) == 0
    out = capsys.readouterr().out
    assert ": not reorderable (only 256px groups), copied unchanged" in out
    assert ", 1 copied, 0 failed (" in out


def test_folder_mode_verbose(tmp_path, counted_model, monkeypatch):
    d = _folder(tmp_path, "multi")
    seen = []
    real = batch.reorder_by_saliency

    def spy(p, *a, **kw):
        seen.append(kw.get("verbose"))
        return real(p, *a, **kw)

    monkeypatch.setattr(batch, "reorder_by_saliency", spy)
    assert cli.main([str(d), str(tmp_path / "out"), "--verbose"]) == 0
    assert seen == [True]
