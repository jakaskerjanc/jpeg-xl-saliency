import shutil
from pathlib import Path

import numpy as np
import pytest

from jxl_saliency import batch
from jxl_saliency.batch import FolderUsageError, list_jxl, reorder_files, reorder_folder
from jxl_saliency.orchestrator import Status, UnsupportedGroupSize

FIX = Path(__file__).parents[2] / "tests" / "fixtures"
MULTI = FIX / "multigroup_container.jxl"
SINGLE = FIX / "single_group.jxl"


class CountingModel:
    """Bottom-right quadrant salient; counts predict() calls."""
    def __init__(self):
        self.calls = 0

    def predict(self, rgb):
        self.calls += 1
        h, w = rgb.shape[:2]
        hm = np.zeros((h, w))
        hm[h // 2:, w // 2:] = 1.0
        return hm


@pytest.fixture
def mixed(tmp_path):
    d = tmp_path / "in"
    d.mkdir()
    shutil.copy(MULTI, d / "a.jxl")
    shutil.copy(SINGLE, d / "b.jxl")
    (d / "notes.txt").write_text("not an image")
    (d / "bad.jxl").write_bytes(b"\x00garbage")
    return d


def test_mixed_folder(mixed, tmp_path):
    out = tmp_path / "out"
    res = reorder_folder(mixed, out, model=CountingModel(), min_benefit=0.0)
    assert [r.path.name for r in res] == ["a.jxl", "b.jxl", "bad.jxl"]
    a, b, bad = res
    assert a.status is Status.REORDERED and a.error is None
    assert (out / "a.jxl").read_bytes() != (mixed / "a.jxl").read_bytes()
    for r in (b, bad):
        assert r.status is Status.NOT_REORDERABLE
        assert (out / r.path.name).read_bytes() == (mixed / r.path.name).read_bytes()
    assert not (out / "notes.txt").exists()


def test_error_continues(mixed, tmp_path, monkeypatch):
    real = batch.reorder_by_saliency

    def flaky(in_path, *a, **kw):
        if Path(in_path).name == "a.jxl":
            raise RuntimeError("boom")
        return real(in_path, *a, **kw)

    monkeypatch.setattr(batch, "reorder_by_saliency", flaky)
    out = tmp_path / "out"
    res = {r.path.name: r for r in reorder_folder(mixed, out, model=CountingModel())}
    assert res["a.jxl"].error == "boom" and res["a.jxl"].status is None
    assert not (out / "a.jxl").exists()
    assert res["b.jxl"].status is Status.NOT_REORDERABLE


def test_no_benefit_copies(tmp_path):
    d = tmp_path / "in"
    d.mkdir()
    shutil.copy(MULTI, d / "a.jxl")
    out = tmp_path / "out"
    (r,) = reorder_folder(d, out, model=CountingModel(), min_benefit=1.1)
    assert r.status is Status.NO_BENEFIT
    assert (out / "a.jxl").read_bytes() == MULTI.read_bytes()


def test_same_dir_refused(mixed):
    before = sorted(p.name for p in mixed.iterdir())
    with pytest.raises(FolderUsageError):
        reorder_folder(mixed, mixed, model=CountingModel())
    assert sorted(p.name for p in mixed.iterdir()) == before


def test_output_is_existing_file_refused(mixed, tmp_path):
    f = tmp_path / "x.jxl"
    f.write_bytes(b"keep")
    with pytest.raises(FolderUsageError):
        reorder_folder(mixed, f, model=CountingModel())
    assert f.read_bytes() == b"keep"


def test_empty_folder(tmp_path):
    d = tmp_path / "in"
    d.mkdir()
    out = tmp_path / "out"
    assert reorder_folder(d, out, model=CountingModel()) == []
    assert out.is_dir()


def test_dump_dir_writes_one_png_per_image(mixed, tmp_path):
    dumps = tmp_path / "maps"
    reorder_folder(mixed, tmp_path / "out", model=CountingModel(), dump_dir=dumps, min_benefit=0.0)
    assert (dumps / "a.png").stat().st_size > 0


def test_on_result_called_per_file_and_stages(mixed, tmp_path):
    seen = []
    res = reorder_folder(mixed, tmp_path / "out", model=CountingModel(),
                         min_benefit=0.0, on_result=seen.append)
    assert seen == res
    assert set(res[0].stages) >= {"read", "num_groups", "predict", "reorder", "write"}
    assert all(r.seconds >= 0 for r in res)


def test_model_shared_across_files(tmp_path):
    d = tmp_path / "in"
    d.mkdir()
    for n in ("a", "b", "c"):
        shutil.copy(MULTI, d / f"{n}.jxl")
    m = CountingModel()
    reorder_folder(d, tmp_path / "out", model=m, min_benefit=0.0)
    assert m.calls == 3


def test_unicode_and_uppercase_names(tmp_path):
    d = tmp_path / "in"
    d.mkdir()
    shutil.copy(MULTI, d / "čaša slika.JXL")
    out = tmp_path / "out"
    (r,) = reorder_folder(d, out, model=CountingModel(), min_benefit=0.0)
    assert r.status is Status.REORDERED
    assert (out / "čaša slika.JXL").exists()


def test_output_dir_inside_input_dir(mixed):
    n_in = len(list_jxl(mixed))
    assert len(reorder_folder(mixed, mixed / "out", model=CountingModel())) == n_in
    assert len(reorder_folder(mixed, mixed / "out", model=CountingModel())) == n_in


def test_reorder_files_keeps_given_order(mixed, tmp_path):
    paths = [mixed / "bad.jxl", mixed / "a.jxl"]
    res = reorder_files(paths, tmp_path / "out", model=CountingModel())
    assert [r.path for r in res] == paths


def test_rerun_into_existing_output_replaces_stale_copies(tmp_path):
    """Re-running into an output folder from an earlier run must not keep a
    stale file for an input that is (now) not reorderable."""
    d = tmp_path / "in"
    d.mkdir()
    shutil.copy(SINGLE, d / "b.jxl")
    out = tmp_path / "out"
    out.mkdir()
    (out / "b.jxl").write_bytes(b"stale output from an earlier run")
    (r,) = reorder_folder(d, out, model=CountingModel())
    assert r.status is Status.NOT_REORDERABLE
    assert (out / "b.jxl").read_bytes() == SINGLE.read_bytes()


def test_unsupported_group_size_is_copied_as_not_reorderable(mixed, tmp_path, monkeypatch):
    def unsupported(in_path, *a, **kw):
        raise UnsupportedGroupSize("only 256px groups are supported")

    monkeypatch.setattr(batch, "reorder_by_saliency", unsupported)
    out = tmp_path / "out"
    res = {r.path.name: r for r in reorder_folder(mixed, out, model=CountingModel())}
    a = res["a.jxl"]
    assert a.error is None and a.status is Status.NOT_REORDERABLE
    assert a.note == "only 256px groups are supported"
    assert (out / "a.jxl").read_bytes() == (mixed / "a.jxl").read_bytes()


def test_verbose_passed_through(mixed, tmp_path, monkeypatch):
    seen = []
    real = batch.reorder_by_saliency

    def spy(in_path, *a, **kw):
        seen.append(kw.get("verbose"))
        return real(in_path, *a, **kw)

    monkeypatch.setattr(batch, "reorder_by_saliency", spy)
    reorder_folder(mixed, tmp_path / "out", model=CountingModel(), verbose=True)
    assert seen and all(v is True for v in seen)
