#!/usr/bin/env python3
"""Folder-style performance benchmark for jxl-saliency.

    python bench/perf.py run --model fake|deepgaze [--passes N] [--device cpu|cuda]
                             [--threads N] [--seed 0] [--out PATH]
    python bench/perf.py compare A.json B.json

`run` processes the real-world corpus (tests/corpus, encoded with cjxl in
`lossy` mode) the way a user processes a folder: one model load, then every
image once per pass, through the same `reorder_files` code the CLI uses. Each
pass uses a fresh seeded shuffle. Per-file, per-stage timings are kept raw in
the JSON result so summaries can be recomputed later.

`compare` reports the median change per metric and flags it only when it is
larger than both runs' spread (IQR across passes) and larger than 5 %.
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
import time
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python" / "tests"))

import corpus_util as cu  # noqa: E402
from jxl_saliency.batch import reorder_files  # noqa: E402
from jxl_saliency.orchestrator import STAGES  # noqa: E402

# Pass 1 is a warm-up (first torch call, cold caches): kept in the JSON and
# shown as the "cold folder run", but left out of medians and spreads. So
# deepgaze measures 4 passes by default, fake 9.
DEFAULT_PASSES = {"deepgaze": 5, "fake": 10}
WARMUP_PASSES = 1
CORPUS_MODE = "lossy"
FLAG_PCT = 5.0
ENV_FIELDS = ("cpu_model", "cpu_count", "torch_threads", "device", "power_profile",
              "on_ac", "python", "torch")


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


def environment(device: str, torch_mod) -> dict:
    import numpy
    dirty = _sh("git", "status", "--porcelain")
    return {
        "git_commit": _sh("git", "rev-parse", "HEAD"),
        "git_dirty": bool(dirty),
        "cpu_model": _cpu_model(),
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
        "numpy": numpy.__version__,
        "torch": getattr(torch_mod, "__version__", None),
        "torch_threads": torch_mod.get_num_threads() if torch_mod else None,
        "device": device,
        "cjxl": cu.cjxl_version(),
        "power_profile": _sh("powerprofilesctl", "get"),
        "on_ac": _on_ac(),
    }


# ------------------------------------------------------------------------ run

def _make_model(model: str, device: str, threads: int | None):
    """Return (model, torch module or None)."""
    if model == "fake":
        return cu.GaussianFakeModel(), None
    import torch
    if threads:
        torch.set_num_threads(threads)
    from jxl_saliency.models.deepgaze import DeepGazeIIE
    return DeepGazeIIE(device=device), torch


def _default_out(model: str) -> Path:
    commit = (_sh("git", "rev-parse", "--short", "HEAD") or "nogit")
    if _sh("git", "status", "--porcelain"):
        commit += "-dirty"
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return REPO / "bench" / "results" / f"{ts}-{commit}-{model}.json"


def run(model: str, passes: int | None = None, device: str = "cpu", threads: int | None = None,
        seed: int = 0, out: Path | None = None, images=None) -> Path:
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
        m, torch_mod = _make_model(model, device, threads)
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
            w0 = time.perf_counter()
            res = reorder_files(order, out_dir, model=m, min_benefit=0.0)
            wall = time.perf_counter() - w0
            result_passes.append({"index": i, "wall_s": wall, "files": [
                {"name": r.path.name, "status": r.status.value if r.status else None,
                 "error": r.error, "num_groups": r.num_groups, "seconds": r.seconds,
                 "stages": r.stages} for r in res]})
            print(f"pass {i + 1}/{passes}: {wall:.2f} s", file=sys.stderr)

    result = {
        "schema": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "env": environment(device, torch_mod),
        "settings": {"model": model, "passes": passes, "seed": seed,
                     "corpus_mode": CORPUS_MODE, "min_benefit": 0.0,
                     "warmup_passes": WARMUP_PASSES,
                     "images": len(images)},
        "startup_s": startup,
        "passes": result_passes,
    }
    out = Path(out) if out else _default_out(model)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1) + "\n")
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
    ra, rb = json.loads(Path(a).read_text()), json.loads(Path(b).read_text())
    diffs = [f"{k} ({ra['env'].get(k)} vs {rb['env'].get(k)})"
             for k in ENV_FIELDS if ra["env"].get(k) != rb["env"].get(k)]
    if ra["settings"].get("model") != rb["settings"].get("model"):
        diffs.append(f"model ({ra['settings'].get('model')} vs {rb['settings'].get('model')})")

    lines = []
    if diffs:
        lines += ["WARNING: environments differ: " + ", ".join(diffs), ""]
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
    r.add_argument("--threads", type=int, help="torch.set_num_threads (deepgaze)")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--out", type=Path)
    c = sub.add_parser("compare", help="compare two result files (A = before, B = after)")
    c.add_argument("a", type=Path)
    c.add_argument("b", type=Path)
    args = ap.parse_args(argv)
    if not cu.tools_available():
        print("error: cjxl and djxl must be on PATH", file=sys.stderr)
        return 2
    if args.cmd == "run":
        run(args.model, args.passes, args.device, args.threads, args.seed, args.out)
    else:
        print(compare(args.a, args.b))
    return 0


if __name__ == "__main__":
    sys.exit(main())
