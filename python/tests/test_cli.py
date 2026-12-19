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


# ---- --json (machine-readable output for scripts and agents) -----------------
import json


def _json_lines(text):
    return [json.loads(l) for l in text.strip().splitlines()]


def test_json_folder_one_object_per_file_then_summary(tmp_path, counted_model, monkeypatch, capsys):
    d = _folder(tmp_path, "multi", "single", "corrupt", "multi")
    real = batch.reorder_by_saliency

    def flaky(p, *a, **kw):
        if p.name.startswith("3-"):
            raise RuntimeError("boom")
        return real(p, *a, **kw)

    monkeypatch.setattr(batch, "reorder_by_saliency", flaky)
    out = tmp_path / "out"
    assert cli.main([str(d), str(out), "--min-benefit", "0", "--json"]) == 1
    rows = _json_lines(capsys.readouterr().out)  # stdout is JSON only
    files, summary = rows[:-1], rows[-1]["summary"]
    assert [Path(r["input"]).name for r in files] == [
        "0-multi.jxl", "1-single.jxl", "2-corrupt.jxl", "3-multi.jxl"]
    # a corrupt file is passed through unchanged, like any non-reorderable one
    assert [r["status"] for r in files] == ["reordered", "not_reorderable", "not_reorderable", "error"]
    assert files[0]["output"] == str(out / "0-multi.jxl") and files[0]["groups"] > 1
    assert files[3]["error"] == "boom" and files[3]["output"] is None
    assert files[0]["error"] is None
    assert summary["files"] == 4 and summary["reordered"] == 1
    assert summary["copied"] == 2 and summary["failed"] == 1
    assert summary["seconds"] >= 0 and summary["model_load_seconds"] >= 0


def test_json_single_file(tmp_path, counted_model, capsys):
    out = tmp_path / "o.jxl"
    src = FIX / "multigroup_container.jxl"
    assert cli.main([str(src), str(out), "--min-benefit", "0", "--json"]) == 0
    (row, summ) = _json_lines(capsys.readouterr().out)
    assert row["input"] == str(src) and row["output"] == str(out)
    assert row["status"] == "reordered" and row["benefit"] >= 0
    assert summ["summary"]["reordered"] == 1


def test_json_single_file_not_reorderable(tmp_path, counted_model, capsys):
    out = tmp_path / "o.jxl"
    assert cli.main([str(FIX / "single_group.jxl"), str(out), "--json"]) == 1
    (row, _) = _json_lines(capsys.readouterr().out)
    assert row["status"] == "not_reorderable" and row["output"] is None


def test_json_reorderable_check(tmp_path, capsys):
    d = _folder(tmp_path, "multi", "single")
    assert cli.main(["--reorderable-check", str(d), "--json"]) == 0
    rows = _json_lines(capsys.readouterr().out)
    assert [(Path(r["input"]).name, r["reorderable"]) for r in rows[:-1]] == [
        ("0-multi.jxl", True), ("1-single.jxl", False)]
    assert rows[-1]["summary"] == {"files": 2, "reorderable": 1}


def test_json_stdout_stays_json_with_verbose(tmp_path, counted_model, capsys):
    d = _folder(tmp_path, "multi")
    assert cli.main([str(d), str(tmp_path / "out"), "--json", "--verbose", "--min-benefit", "0"]) == 0
    cap = capsys.readouterr()
    _json_lines(cap.out)          # every stdout line parses
    assert "groups, benefit" in cap.err  # the verbose line went to stderr


def test_model_setup_failure_is_a_clean_error(tmp_path, monkeypatch, capsys):
    from jxl_saliency.models.weights import ModelSetupError

    def fail(name, device):
        raise ModelSetupError("could not download https://example/x: offline")

    monkeypatch.setattr(cli, "_make_model", fail)
    d = _folder(tmp_path, "multi")
    assert cli.main([str(d), str(tmp_path / "out")]) == 1
    assert cli.main([str(FIX / "multigroup_container.jxl"), str(tmp_path / "o.jxl")]) == 1
    err = capsys.readouterr().err
    assert err.count("error: could not load the saliency model: could not download") == 2
