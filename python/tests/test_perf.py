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


# ---- compare ------------------------------------------------------------------

ENV = {"cpu_model": "X", "cpu_count": 8, "torch_threads": 4, "device": "cpu",
       "power_profile": "performance", "on_ac": True, "python": "3.13.0", "torch": "2.16"}


def _result(tmp_path, name, totals, env=None, reorder=0.001):
    r = {"schema": 1, "env": {**ENV, **(env or {})}, "settings": {"model": "fake"},
         "startup_s": 0.0,
         "passes": [{"index": i, "wall_s": t,
                     "files": [{"name": "a.jxl", "seconds": t,
                                "stages": {"decode_pixels": t * 0.9, "reorder": reorder}}]}
                    for i, t in enumerate(totals)]}
    p = tmp_path / name
    p.write_text(json.dumps(r))
    return p


def _row(report, metric):
    line = next(l for l in report.splitlines() if l.startswith(metric + " "))
    return [c.strip() for c in line.split("|")]


def test_compare_flags_real_slowdown(perf, tmp_path):
    rep = perf.compare(_result(tmp_path, "a", [10, 10.2, 9.9]), _result(tmp_path, "b", [12, 12.1, 11.9]))
    assert _row(rep, "total")[-1] == "slower"
    assert _row(rep, "total")[3].startswith("+")


def test_compare_flags_speedup(perf, tmp_path):
    rep = perf.compare(_result(tmp_path, "a", [12, 12.1, 11.9]), _result(tmp_path, "b", [10, 10.2, 9.9]))
    assert _row(rep, "total")[-1] == "faster"


def test_compare_ignores_noise(perf, tmp_path):
    rep = perf.compare(_result(tmp_path, "a", [10, 11, 9]), _result(tmp_path, "b", [10.3, 11.2, 9.4]))
    assert _row(rep, "total")[-1] == "~same"


def test_compare_small_change_under_5pct(perf, tmp_path):
    rep = perf.compare(_result(tmp_path, "a", [10.0, 10.01, 9.99]), _result(tmp_path, "b", [10.3, 10.31, 10.29]))
    assert _row(rep, "total")[-1] == "~same"


def test_compare_single_pass(perf, tmp_path):
    rep = perf.compare(_result(tmp_path, "a", [10]), _result(tmp_path, "b", [12]))
    assert _row(rep, "total")[-1] == "slower"


def test_compare_reports_stages(perf, tmp_path):
    rep = perf.compare(_result(tmp_path, "a", [10, 10, 10], reorder=0.001),
                       _result(tmp_path, "b", [10, 10, 10], reorder=0.002))
    assert _row(rep, "reorder")[-1] == "slower"
    assert _row(rep, "decode_pixels")[-1] == "~same"


def test_compare_warns_on_env_diff(perf, tmp_path):
    rep = perf.compare(_result(tmp_path, "a", [10]), _result(tmp_path, "b", [10], env={"power_profile": "balanced"}))
    assert "WARNING: environments differ: power_profile" in rep


def test_compare_no_warning_when_same_env(perf, tmp_path):
    rep = perf.compare(_result(tmp_path, "a", [10]), _result(tmp_path, "b", [10]))
    assert "WARNING" not in rep


# ---- review fix: pass 1 is warm-up ------------------------------------------

def test_first_pass_is_warmup_excluded_from_stats(perf):
    r = {"passes": [{"wall_s": t, "files": []} for t in (114.7, 82.3, 95.0)]}
    assert perf.metric_series(r)["total"] == [82.3, 95.0]
    single = {"passes": [{"wall_s": 10.0, "files": []}]}
    assert perf.metric_series(single)["total"] == [10.0]   # nothing to drop


def test_compare_catches_uniform_15pct_slowdown_on_real_deepgaze_shape(perf, tmp_path):
    """Reviewer's scenario: the real 3-pass DeepGaze baseline (cold first
    pass) scaled by 1.15 used to be reported as '~same'."""
    a = _result(tmp_path, "a", [114.7, 82.3, 95.0])
    b = _result(tmp_path, "b", [t * 1.15 for t in (114.7, 82.3, 95.0)])
    assert _row(perf.compare(a, b), "total")[-1] == "slower"


def test_deepgaze_default_passes(perf):
    assert perf.DEFAULT_PASSES == {"deepgaze": 5, "fake": 10}
