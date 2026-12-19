#!/usr/bin/env python3
"""Folder-style performance benchmark for jxl-saliency.

    python bench/perf.py run --model fake|deepgaze [--passes N] [--device cpu|cuda]
                             [--threads N] [--seed 0] [--out PATH] [--cooldown C]
    python bench/perf.py compare A.json B.json

`run` processes the real-world corpus (tests/corpus, encoded with cjxl in
`lossy` mode) the way a user processes a folder: one model load, then every
image once per pass, through the same `reorder_files` code the CLI uses. Each
pass uses a fresh seeded shuffle. Per-file, per-stage timings are kept raw in
the JSON result so summaries can be recomputed later.

Each pass records how long the CPU was thermally throttled and its peak
temperature; `--cooldown C` waits for the CPU to cool to C °C before each pass.

`compare` reports the median change per metric and flags it only when it is
larger than both runs' spread (IQR across passes) and larger than 5 %. It
warns when the runs differ in environment or settings, came from a dirty
tree, or were throttled by noticeably different amounts.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import random
import shutil
import statistics as st
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python" / "tests"))

import corpus_util as cu  # noqa: E402
from jxl_saliency.batch import reorder_files  # noqa: E402
from jxl_saliency.orchestrator import STAGES  # noqa: E402

# Pass 1 is a warm-up (first model call, cold caches): kept in the JSON and
# shown as the "cold folder run", but left out of medians and spreads. So
# deepgaze measures 4 passes by default, fake 9.
DEFAULT_PASSES = {"deepgaze": 5, "fake": 10}
WARMUP_PASSES = 1
CORPUS_MODE = "lossy"
FLAG_PCT = 5.0
# "torch"/"torch_threads" are kept so runs from before the switch to
# onnxruntime still compare (and are flagged as a different runtime).
ENV_FIELDS = ("cpu_model", "cpu_count", "threads", "device", "power_profile",
              "on_ac", "python", "onnxruntime", "torch", "torch_threads",
              "decoder", "djxl", "cjxl")
SETTINGS_FIELDS = ("model", "images", "corpus_mode", "warmup_passes")
THROTTLE_WARN_PCT = 1.0   # warn when A and B differ by more than this many points


# ---------------------------------------------------------------- environment

def _sh(*cmd: str) -> str | None:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, cwd=REPO, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def _cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def _on_ac() -> bool | None:
    for p in Path("/sys/class/power_supply").glob("A*/online"):
        try:
            return p.read_text().strip() == "1"
        except OSError:
            pass
    return None


def _decoder() -> str:
    """The backend `pixels.load_rgb` uses. Results recorded before pillow-jxl-plugin
    became required may say "djxl"; `compare` warns when two runs differ."""
    from importlib.metadata import version
    return f"pillow_jxl {version('pillow-jxl-plugin')}"


def _tool_version(tool: str) -> str | None:
    try:
        out = subprocess.run([tool, "--version"], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return None
    lines = (out.stdout or out.stderr).splitlines()
    return lines[0].strip() if lines else None


# -------------------------------------------------------------------- thermal

def throttle_ms() -> int | None:
    """Total ms the CPU package has been thermally throttled since boot
    (Linux x86 only), or None if unavailable."""
    vals = []
    for p in Path("/sys/devices/system/cpu").glob("cpu[0-9]*/thermal_throttle/package_throttle_total_time_ms"):
        try:
            vals.append(int(p.read_text()))
        except (OSError, ValueError):
            pass
    return max(vals) if vals else None   # every core repeats its package's counter


def cpu_temp_c() -> float | None:
    """CPU package temperature in °C, or None if no sensor is found."""
    for hw in Path("/sys/class/hwmon").glob("hwmon*"):
        try:
            name = (hw / "name").read_text().strip()
        except OSError:
            continue
        if name in ("coretemp", "k10temp", "zenpower"):
            try:
                return int((hw / "temp1_input").read_text()) / 1000
            except (OSError, ValueError):
                pass
    for tz in Path("/sys/class/thermal").glob("thermal_zone*"):
        try:
            if (tz / "type").read_text().strip() == "x86_pkg_temp":
                return int((tz / "temp").read_text()) / 1000
        except (OSError, ValueError):
            pass
    return None


def wait_cool(target_c: float, timeout: float = 600, poll: float = 5) -> float:
    """Sleep until the CPU is at or below `target_c`. Returns seconds waited.
    Gives up (with a warning) after `timeout` s or if no sensor is found."""
    t = cpu_temp_c()
    if t is None:
        print("warning: --cooldown ignored, CPU temperature unavailable", file=sys.stderr)
        return 0
    waited = 0
    while t is not None and t > target_c:
        if waited >= timeout:
            print(f"warning: CPU still {t:.0f} °C after {waited:.0f} s, starting anyway",
                  file=sys.stderr)
            break
        time.sleep(poll)
        waited += poll
        t = cpu_temp_c()
    return waited


class PeakTemp:
    """Samples `cpu_temp_c` in a background thread; `.peak` after exit."""

    def __init__(self, interval: float = 0.5):
        self.interval, self.peak = interval, None
        self._stop = threading.Event()

    def _sample(self):
        t = cpu_temp_c()
        if t is not None and (self.peak is None or t > self.peak):
            self.peak = t

    def _loop(self):
        while not self._stop.wait(self.interval):
            self._sample()

    def __enter__(self):
        self._sample()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()
        self._sample()


def environment(device: str, ort_mod, threads: int | None = None) -> dict:
    import numpy
    dirty = _sh("git", "status", "--porcelain", "--untracked-files=no")
    return {
        "git_commit": _sh("git", "rev-parse", "HEAD"),
        "git_dirty": bool(dirty),
        "cpu_model": _cpu_model(),
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
        "numpy": numpy.__version__,
        "onnxruntime": getattr(ort_mod, "__version__", None),
        "threads": threads if ort_mod else None,  # None: onnxruntime's default
        "torch": None,
        "torch_threads": None,
        "device": device,
        "cjxl": _tool_version("cjxl"),  # None when not installed
        "djxl": _tool_version(os.environ.get("DJXL", "djxl")),
        "decoder": _decoder(),
        "power_profile": _sh("powerprofilesctl", "get"),
        "on_ac": _on_ac(),
    }


# ------------------------------------------------------------------------ run

def _make_model(model: str, device: str, threads: int | None):
    """Return (model, onnxruntime module or None)."""
    if model == "fake":
        return cu.GaussianFakeModel(), None
    import onnxruntime
    from jxl_saliency.models.deepgaze import DeepGazeIIE
    return DeepGazeIIE(device=device, threads=threads), onnxruntime


def _default_out(model: str) -> Path:
    commit = (_sh("git", "rev-parse", "--short", "HEAD") or "nogit")
    if _sh("git", "status", "--porcelain", "--untracked-files=no"):
        commit += "-dirty"
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return REPO / "bench" / "results" / f"{ts}-{commit}-{model}.json"


def run(model: str, passes: int | None = None, device: str = "cpu", threads: int | None = None,
        seed: int = 0, out: Path | None = None, images=None,
        cooldown: float | None = None) -> Path:
    images = cu.load_manifest() if images is None else images
    passes = passes or DEFAULT_PASSES[model]
    encoded = cu.encode_all(images, [CORPUS_MODE])  # not timed

    with tempfile.TemporaryDirectory() as td:
        in_dir, out_dir = Path(td) / "in", Path(td) / "out"
        in_dir.mkdir()
        paths = []
        for img in images:
            p = in_dir / f"{img.file.stem}.jxl"
            shutil.copyfile(encoded[(img.file.stem, CORPUS_MODE)], p)
            paths.append(p)

        t0 = time.perf_counter()
        m, ort_mod = _make_model(model, device, threads)
        if model == "fake":
            # Warm the shape-memoised heatmaps from manifest dimensions (no
            # decoding). load_rgb returns the displayed image, so EXIF
            # orientations 5-8 swap width and height.
            import numpy as np
            for img in images:
                w, h = img.width, img.height
                if img.exif_orientation >= 5:
                    w, h = h, w
                m.predict(np.empty((h, w, 3), np.uint8))
        startup = time.perf_counter() - t0

        result_passes = []
        for i in range(passes):
            order = paths[:]
            random.Random(seed + i).shuffle(order)
            waited = wait_cool(cooldown) if cooldown is not None else 0
            th0 = throttle_ms()
            with PeakTemp() as temp:
                w0 = time.perf_counter()
                res = reorder_files(order, out_dir, model=m, min_benefit=0.0)
                wall = time.perf_counter() - w0
            th1 = throttle_ms()
            throttled = th1 - th0 if th0 is not None and th1 is not None else None
            result_passes.append({
                "index": i, "wall_s": wall, "throttled_ms": throttled,
                "peak_temp_c": temp.peak, "cooldown_wait_s": waited, "files": [
                {"name": r.path.name, "status": r.status.value if r.status else None,
                 "error": r.error, "num_groups": r.num_groups, "seconds": r.seconds,
                 "stages": r.stages} for r in res]})
            extra = "" if temp.peak is None else f", peak {temp.peak:.0f} °C"
            if throttled:
                extra += f", throttled {throttled / 1000:.1f} s"
            print(f"pass {i + 1}/{passes}: {wall:.2f} s{extra}", file=sys.stderr)

    result = {
        "schema": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "env": environment(device, ort_mod, threads),
        "settings": {"model": model, "passes": passes, "seed": seed,
                     "corpus_mode": CORPUS_MODE, "min_benefit": 0.0,
                     "warmup_passes": WARMUP_PASSES, "cooldown_c": cooldown,
                     "images": len(images)},
        "startup_s": startup,
        "passes": result_passes,
    }
    out = Path(out) if out else _default_out(model)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(summary(result))
    print(f"\nwrote {out}")
    return out


# -------------------------------------------------------------------- metrics

def measured_passes(result: dict) -> list[dict]:
    """Passes used for statistics: all but the warm-up pass(es), unless that
    would leave none."""
    passes = result["passes"]
    return passes[WARMUP_PASSES:] if len(passes) > WARMUP_PASSES else passes


def metric_series(result: dict) -> dict[str, list[float]]:
    """Per measured pass: `total` = pass wall time, each stage = sum over files."""
    passes = measured_passes(result)
    series = {"total": [p["wall_s"] for p in passes]}
    for s in STAGES:
        series[s] = [sum(f["stages"].get(s, 0.0) for f in p["files"]) for p in passes]
    return series


def _iqr(xs: list[float]) -> float:
    if len(xs) < 2:
        return 0.0
    q = st.quantiles(xs, n=4, method="inclusive")
    return q[2] - q[0]


def throttled_pct(result: dict) -> float | None:
    """% of measured wall time the CPU was thermally throttled, or None if
    the result has no throttle data."""
    passes = measured_passes(result)
    ms = [p.get("throttled_ms") for p in passes]
    if any(m is None for m in ms):
        return None
    wall = sum(p["wall_s"] for p in passes)
    return sum(ms) / 1000 / wall * 100 if wall else 0.0


def _peak(result: dict) -> str:
    peaks = [p["peak_temp_c"] for p in measured_passes(result) if p.get("peak_temp_c") is not None]
    return f"{max(peaks):.0f} °C" if peaks else "unknown"


def _thermal_line(result: dict) -> str:
    pct = throttled_pct(result)
    peaks = [p["peak_temp_c"] for p in measured_passes(result) if p.get("peak_temp_c") is not None]
    parts = []
    if peaks:
        parts.append(f"peak CPU {max(peaks):.0f} °C")
    parts.append("throttling unknown" if pct is None else f"throttled {pct:.1f}% of measured time")
    return "thermal: " + ", ".join(parts)


def summary(result: dict) -> str:
    s = result["settings"]
    passes = measured_passes(result)
    walls = [p["wall_s"] for p in passes]
    n_warm = len(result["passes"]) - len(passes)
    lines = [f"model {s['model']}, {s['images']} images, {len(result['passes'])} passes "
             f"({n_warm} warm-up + {len(passes)} measured)",
             f"startup (imports + model load): {result['startup_s']:.2f} s",
             f"pass 1 (cold folder run): {result['passes'][0]['wall_s']:.2f} s",
             f"median measured pass: {st.median(walls):.2f} s  (IQR {_iqr(walls):.2f} s)",
             _thermal_line(result),
             "", "per-stage median of per-pass sums (measured passes):"]
    for name, xs in metric_series(result).items():
        if name != "total" and any(xs):
            lines.append(f"  {name:<14} {st.median(xs):8.3f} s")
    lines += ["", "per image (median s, min–max):"]
    per = {}
    for p in passes:
        for f in p["files"]:
            per.setdefault(f["name"], []).append(f["seconds"])
    for name in sorted(per):
        xs = per[name]
        lines.append(f"  {name:<52} {st.median(xs):7.3f}  ({min(xs):.3f}–{max(xs):.3f})")
    errors = [f for p in passes for f in p["files"] if f["error"]]
    if errors:
        lines.append(f"\n{len(errors)} file errors, e.g. {errors[0]['name']}: {errors[0]['error']}")
    return "\n".join(lines)


# -------------------------------------------------------------------- compare

def compare(a: Path, b: Path) -> str:
    """Report per-metric medians of A (before) and B (after). A change is
    flagged only if it exceeds both runs' spread (IQR across passes) and 5 %."""
    ra, rb = json.loads(Path(a).read_text(encoding="utf-8")), json.loads(Path(b).read_text(encoding="utf-8"))
    diffs = [f"{k} ({ra['env'].get(k)} vs {rb['env'].get(k)})"
             for k in ENV_FIELDS if ra["env"].get(k) != rb["env"].get(k)]
    diffs += [f"{k} ({ra['settings'].get(k)} vs {rb['settings'].get(k)})"
              for k in SETTINGS_FIELDS if ra["settings"].get(k) != rb["settings"].get(k)]

    lines = []
    if diffs:
        lines.append("WARNING: environments differ: " + ", ".join(diffs))
    for label, r in (("A", ra), ("B", rb)):
        if r["env"].get("git_dirty"):
            lines.append(f"WARNING: {label} was run with uncommitted changes "
                         f"(commit {str(r['env'].get('git_commit'))[:7]} is not what ran)")
    pa, pb = throttled_pct(ra), throttled_pct(rb)
    if pa is not None and pb is not None:
        # Equal throttling slows both runs alike; only a difference biases the result.
        if abs(pa - pb) > THROTTLE_WARN_PCT:
            lines.append(f"WARNING: throttling differs: A {pa:.1f}% vs B {pb:.1f}% of measured "
                         "time (try --cooldown, AC power, letting the machine cool between runs)")
        lines.append(f"thermal: A throttled {pa:.1f}%, peak {_peak(ra)}; "
                     f"B throttled {pb:.1f}%, peak {_peak(rb)}")
    if lines:
        lines.append("")
    lines += [f"A: {a}", f"B: {b}", "",
              f"{'metric':<14} | {'A median':>10} | {'B median':>10} | {'Δ%':>8} | verdict",
              "-" * 62]
    sa, sb = metric_series(ra), metric_series(rb)
    for name in sa:
        xa, xb = sa[name], sb[name]
        if not any(xa) and not any(xb):
            continue  # stage never ran in either result
        ma, mb = st.median(xa), st.median(xb)
        pct = (mb - ma) / ma * 100 if ma else float("inf")
        if abs(mb - ma) > max(_iqr(xa), _iqr(xb)) and abs(pct) > FLAG_PCT:
            verdict = "slower" if mb > ma else "faster"
        else:
            verdict = "~same"
        lines.append(f"{name:<14} | {ma:10.4f} | {mb:10.4f} | {pct:+7.1f}% | {verdict}")
    return "\n".join(lines)


# ------------------------------------------------------------------------ cli

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="benchmark the corpus as a folder")
    r.add_argument("--model", choices=["deepgaze", "fake"], required=True)
    r.add_argument("--passes", type=int, help="default: 5 deepgaze, 10 fake (pass 1 is warm-up)")
    r.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    r.add_argument("--threads", type=int, help="onnxruntime intra-op threads (deepgaze; default: all cores)")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--out", type=Path)
    r.add_argument("--cooldown", type=float, metavar="C",
                   help="before each pass, wait (up to 10 min) until the CPU is at or below C °C")
    c = sub.add_parser("compare", help="compare two result files (A = before, B = after)")
    c.add_argument("a", type=Path)
    c.add_argument("b", type=Path)
    args = ap.parse_args(argv)
    if args.cmd == "run":
        if not cu.tools_available():
            print("error: cjxl and djxl must be on PATH", file=sys.stderr)
            return 2
        run(args.model, args.passes, args.device, args.threads, args.seed, args.out,
            cooldown=args.cooldown)
    else:
        print(compare(args.a, args.b))
    return 0


if __name__ == "__main__":
    sys.exit(main())
