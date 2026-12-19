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
    r = json.loads(out.read_text(encoding="utf-8"))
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

ENV = {"cpu_model": "X", "cpu_count": 8, "threads": 4, "device": "cpu",
       "power_profile": "performance", "on_ac": True, "python": "3.13.0", "onnxruntime": "1.32.0"}


def _result(tmp_path, name, totals, env=None, reorder=0.001):
    r = {"schema": 1, "env": {**ENV, **(env or {})}, "settings": {"model": "fake"},
         "startup_s": 0.0,
         "passes": [{"index": i, "wall_s": t,
                     "files": [{"name": "a.jxl", "seconds": t,
                                "stages": {"decode_pixels": t * 0.9, "reorder": reorder}}]}
                    for i, t in enumerate(totals)]}
    p = tmp_path / name
    p.write_text(json.dumps(r), encoding="utf-8")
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


# ---- review fix: decoder, settings and dirty-tree warnings ------------------

def test_environment_records_decoder_and_djxl(perf):
    env = perf.environment("cpu", None)
    assert env["decoder"].startswith("pillow_jxl ")
    assert "djxl" in env and "cjxl" in env
    assert {"cjxl", "djxl", "decoder"} <= set(perf.ENV_FIELDS)


def test_compare_warns_on_decoder_diff(perf, tmp_path):
    rep = perf.compare(_result(tmp_path, "a", [10], env={"decoder": "djxl"}),
                       _result(tmp_path, "b", [10], env={"decoder": "pillow_jxl 1.3"}))
    assert "WARNING: environments differ: decoder" in rep


def _edit(path, fn):
    r = json.loads(path.read_text(encoding="utf-8"))
    fn(r)
    path.write_text(json.dumps(r), encoding="utf-8")
    return path


def test_compare_warns_on_settings_diff(perf, tmp_path):
    a = _edit(_result(tmp_path, "a", [10]), lambda r: r["settings"].update(images=25, corpus_mode="lossy"))
    b = _edit(_result(tmp_path, "b", [10]), lambda r: r["settings"].update(images=3, corpus_mode="lossy"))
    rep = perf.compare(a, b)
    assert "images (25 vs 3)" in rep


def test_compare_warns_on_dirty_tree(perf, tmp_path):
    a = _result(tmp_path, "a", [10], env={"git_dirty": False})
    b = _result(tmp_path, "b", [10], env={"git_dirty": True})
    rep = perf.compare(a, b)
    assert "WARNING: B was run with uncommitted changes" in rep
    assert "A was run with uncommitted" not in rep


def test_compare_does_not_need_cjxl(perf, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(perf.cu, "tools_available", lambda: False)
    a, b = _result(tmp_path, "a", [10]), _result(tmp_path, "b", [10])
    assert perf.main(["compare", str(a), str(b)]) == 0
    assert perf.main(["run", "--model", "fake"]) == 2


# ---- thermal ------------------------------------------------------------------

def test_thermal_readers_return_number_or_none(perf):
    for v in (perf.throttle_ms(), perf.cpu_temp_c()):
        assert v is None or isinstance(v, (int, float))


def _throttled(path, ms_per_pass, peak=95.0):
    def fn(r):
        for p in r["passes"]:
            p["throttled_ms"] = ms_per_pass
            p["peak_temp_c"] = peak
    return _edit(path, fn)


def test_compare_warns_when_throttling_differs(perf, tmp_path):
    a = _throttled(_result(tmp_path, "a", [10, 10, 10]), 0)
    b = _throttled(_result(tmp_path, "b", [10, 10, 10]), 500)   # 5 % of 10 s
    rep = perf.compare(a, b)
    assert "WARNING: throttling differs: A 0.0% vs B 5.0% of measured time" in rep


def test_compare_equal_throttling_is_info_not_warning(perf, tmp_path):
    """A laptop that throttles the same amount in both runs biases neither."""
    a = _throttled(_result(tmp_path, "a", [10, 10, 10]), 600)
    b = _throttled(_result(tmp_path, "b", [10, 10, 10]), 650)
    rep = perf.compare(a, b)
    assert "WARNING" not in rep
    assert "thermal: A throttled 6.0%, peak 95 °C; B throttled 6.5%, peak 95 °C" in rep


def test_compare_no_thermal_line_when_unknown(perf, tmp_path):
    a = _throttled(_result(tmp_path, "a", [10, 10, 10]), 50)
    b = _result(tmp_path, "b", [10, 10, 10])                    # old result: no field
    rep = perf.compare(a, b)
    assert "throttl" not in rep and "WARNING" not in rep


def test_git_dirty_ignores_untracked_files(perf, monkeypatch):
    """Writing a result file into the repo must not mark the next run dirty."""
    calls = []
    monkeypatch.setattr(perf, "_sh", lambda *cmd: calls.append(cmd) or "")
    perf.environment("cpu", None)
    status = [c for c in calls if c[:2] == ("git", "status")]
    assert status and all("--untracked-files=no" in c for c in status)


def test_wait_cool_waits_until_target(perf, monkeypatch):
    temps = iter([80.0, 70.0, 59.0, 50.0])
    sleeps = []
    monkeypatch.setattr(perf, "cpu_temp_c", lambda: next(temps))
    monkeypatch.setattr(perf.time, "sleep", sleeps.append)
    waited = perf.wait_cool(60.0, timeout=600, poll=5)
    assert sleeps == [5, 5] and waited == 10


def test_wait_cool_gives_up_after_timeout(perf, monkeypatch, capsys):
    monkeypatch.setattr(perf, "cpu_temp_c", lambda: 90.0)
    monkeypatch.setattr(perf.time, "sleep", lambda s: None)
    assert perf.wait_cool(60.0, timeout=20, poll=5) == 20
    assert "still 90" in capsys.readouterr().err


def test_wait_cool_without_sensor_warns_and_returns(perf, monkeypatch, capsys):
    monkeypatch.setattr(perf, "cpu_temp_c", lambda: None)
    monkeypatch.setattr(perf.time, "sleep", lambda s: pytest.fail("should not sleep"))
    assert perf.wait_cool(60.0) == 0
    assert "temperature unavailable" in capsys.readouterr().err


@pytest.mark.skipif(not cu.tools_available(), reason="needs cjxl and djxl")
def test_run_records_thermal_and_cooldown(perf, tmp_path, monkeypatch):
    ticks = iter(range(0, 10_000, 100))
    monkeypatch.setattr(perf, "throttle_ms", lambda: next(ticks))
    monkeypatch.setattr(perf, "cpu_temp_c", lambda: 55.0)
    small = min((i for i in cu.load_manifest() if cu.expected_reorderable(i, "lossy")),
                key=lambda i: i.width * i.height)
    out = perf.run("fake", passes=2, out=tmp_path / "r.json", images=[small], cooldown=60.0)
    r = json.loads(out.read_text(encoding="utf-8"))
    assert r["settings"]["cooldown_c"] == 60.0
    for p in r["passes"]:
        assert p["throttled_ms"] == 100
        assert p["peak_temp_c"] == 55.0
        assert p["cooldown_wait_s"] == 0
