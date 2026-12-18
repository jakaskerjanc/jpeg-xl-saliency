import importlib.util
import json
import os
from pathlib import Path

import pytest

import corpus_util as cu
from jxl_saliency.orchestrator import STAGES

PERF = Path(__file__).parents[2] / "bench" / "perf.py"


def _load():
    spec = importlib.util.spec_from_file_location("perf", PERF)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def perf():
    return _load()


@pytest.mark.skipif(not cu.tools_available(), reason="needs cjxl and djxl")
def test_run_fake_smoke(perf, tmp_path):
    small = sorted((i for i in cu.load_manifest() if cu.expected_reorderable(i, "lossy")),
                   key=lambda i: i.width * i.height)[:3]
    out = perf.run("fake", passes=2, device="cpu", threads=None, seed=0,
                   out=tmp_path / "r.json", images=small)
    assert out == tmp_path / "r.json"
    r = json.loads(out.read_text())
    assert r["schema"] == 1
    assert r["settings"]["model"] == "fake" and r["settings"]["passes"] == 2
    assert r["settings"]["min_benefit"] == 0.0
    assert r["env"]["cpu_count"] == os.cpu_count()
    assert r["startup_s"] >= 0
    assert len(r["passes"]) == 2
    names = sorted(f"{i.file.stem}.jxl" for i in small)
    for p in r["passes"]:
        assert sorted(f["name"] for f in p["files"]) == names
        assert p["wall_s"] > 0
        for f in p["files"]:
            assert f["error"] is None
            assert f["status"] == "reordered"
            assert set(f["stages"]) <= set(STAGES)
    orders = [[f["name"] for f in p["files"]] for p in r["passes"]]
    assert any(o != names for o in orders), "each pass should use a shuffled order"


@pytest.mark.skipif(not cu.tools_available(), reason="needs cjxl and djxl")
def test_fake_heatmaps_built_only_at_startup(perf, tmp_path, monkeypatch):
    """The fake model's heatmaps are prepared during startup from manifest
    dimensions, so no heatmap is computed inside the timed passes. Includes
    an EXIF-rotated image, whose displayed shape has width/height swapped."""
    built = []

    class Spy(cu.GaussianFakeModel):
        def predict(self, rgb):
            if rgb.shape[:2] not in self._cache:
                built.append(rgb.shape[:2])
            return super().predict(rgb)

    monkeypatch.setattr(cu, "GaussianFakeModel", Spy)
    rotated = next(i for i in cu.load_manifest() if i.exif_orientation != 1)
    small = min((i for i in cu.load_manifest() if cu.expected_reorderable(i, "lossy")),
                key=lambda i: i.width * i.height)
    perf.run("fake", passes=2, device="cpu", threads=None, seed=0,
             out=tmp_path / "r.json", images=[rotated, small])
    assert len(built) == 2, built   # one per image, none during the passes
