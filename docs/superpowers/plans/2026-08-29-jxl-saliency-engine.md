# JXL Saliency Engine + CLI — Implementation Plan (Plan 2 of 2)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the Python saliency layer and `jxl-saliency` CLI that predict where a
viewer looks, rank a JXL image's 256×256 groups by saliency, and drive Plan 1's lossless
`reorder(bytes, order)` to emit a file whose salient regions sharpen first — with a no-op
guard that copies the input through unchanged when reordering wouldn't help.

**Architecture:** A model-agnostic pipeline: `load_rgb` (pixels) → `SaliencyModel.predict`
(DeepGaze IIE by default, swappable via a Protocol) → `rank_groups` (pure, raster-order
group means) → `expected_benefit` guard → Plan 1's Rust `reorder`. An orchestrator wires
these; a thin argparse CLI wraps the orchestrator. The ML stack (torch/DeepGaze) is an
optional extra so the ranking/orchestration logic is testable with an injected fake model.

**Tech Stack:** Python 3.9+, numpy, Pillow (base); torch + `deepgaze-pytorch` (extra);
libjxl ≥ 0.12 `djxl` (pixel decode + partial-decode benchmark). Consumes the compiled
`jxl_saliency._reorder` from Plan 1.

**Spec:** `docs/superpowers/specs/2026-08-29-jxl-saliency-reorder-design.md`

## Global Constraints

- **Lossless invariant is delegated, not re-implemented.** All byte rewriting goes through
  Plan 1's `jxl_saliency._reorder.reorder`; this plan never touches the codestream.
- **Never re-encode pixels.** Decoded RGB is used *only* to feed the saliency model.
- **Model is swappable** behind the `SaliencyModel` protocol (`predict(rgb) -> heatmap`);
  DeepGaze IIE now, SUM later, without touching `rank_groups`/orchestrator.
- **ML stack is an optional extra** (`pip install 'jxl-saliency[deepgaze]'`); base install
  (numpy+Pillow) must import and run everything except the DeepGaze model.
- **Group size is 256px in v1.** The raster group grid (`ceil(w/256)`×`ceil(h/256)`) MUST
  equal Plan 1's `num_hf_groups(data)`; on mismatch, fail loud (`UnsupportedGroupSize`) —
  never emit a possibly-misaligned order.
- **Group indexing is raster order** (`index = row*cols + col`), matching JXL group numbering
  and Plan 1's `order` argument (a permutation of `0..num_groups-1`).
- **No-op guard:** if expected benefit < threshold, copy input through unchanged.
- **Partial-decode / pixel-decode needs libjxl ≥ 0.12** `djxl` (`--allow_partial_files` for
  the benchmark); tests that need it skip when it is absent.
- Consumes only `jxl_saliency.reorder` / `jxl_saliency.num_hf_groups` from Plan 1.

---

## File Structure

```
python/jxl_saliency/pixels.py          # load_rgb: .jxl/.jpg/.png -> (rgb, w, h)
python/jxl_saliency/saliency.py        # SaliencyModel protocol, rank_groups, expected_benefit
python/jxl_saliency/models/__init__.py # namespace for swappable models
python/jxl_saliency/models/deepgaze.py # DeepGazeIIE adapter (torch extra)
python/jxl_saliency/orchestrator.py    # reorder_by_saliency: wires the pipeline + guards
python/jxl_saliency/cli.py             # argparse CLI, entry point jxl-saliency
python/jxl_saliency/bench.py           # bytes-until-sharp benefit metric (libjxl partial decode)
python/jxl_saliency/__init__.py        # (modify) re-export public API
pyproject.toml                         # (modify) deps, extras, [project.scripts]
demo/render_progressive.py             # truncate+decode prefixes into frame PNGs
demo/index.html                        # static side-by-side progressive viewer
demo/README.md                         # how to build/view the demo
python/tests/test_pixels.py
python/tests/test_rank_groups.py
python/tests/test_expected_benefit.py
python/tests/test_deepgaze.py          # integration; skips without torch/weights
python/tests/test_orchestrator.py      # fake model; real Plan-1 reorder
python/tests/test_cli.py               # CLI wiring + reorderable-check + golden e2e
python/tests/test_bench.py             # skips without djxl >=0.12
```

**Responsibilities:** `pixels` knows only decoding-to-RGB. `saliency` owns the model
contract + pure ranking/guard math (no torch). `models/deepgaze` isolates the ML dependency.
`orchestrator` is the only place the pieces meet and the only caller of Plan 1's `reorder`.
`cli` is argument parsing + exit codes over the orchestrator. `bench` is an offline
measurement tool. The fake-model seam in tests keeps everything but `models/deepgaze`
testable without the ML stack.

**Fixtures:** reuse Plan 1's committed `tests/fixtures/*.jxl`
(`multigroup_container.jxl`, `single_group.jxl`). From `python/tests/`, the repo root is
`Path(__file__).parents[2]`.

---

## Task 1: `pixels.load_rgb` — decode any source to RGB

**Files:**
- Create: `python/jxl_saliency/pixels.py`
- Modify: `pyproject.toml` (add base deps `numpy`, `pillow`)
- Test: `python/tests/test_pixels.py`

**Interfaces:**
- Consumes: nothing from this plan.
- Produces: `pixels.load_rgb(path) -> (np.ndarray[H,W,3] uint8, width:int, height:int)`.
  `.jxl` decodes via `pillow-jxl-plugin` if importable, else shells `djxl` (`$DJXL`).

- [ ] **Step 1: Write the failing test**

```python
# python/tests/test_pixels.py
import numpy as np
from PIL import Image
from jxl_saliency.pixels import load_rgb

def test_load_png_returns_rgb_uint8(tmp_path):
    p = tmp_path / "src.png"
    Image.fromarray(np.full((40, 60, 3), 128, np.uint8)).save(p)
    rgb, w, h = load_rgb(p)
    assert rgb.dtype == np.uint8
    assert rgb.shape == (40, 60, 3)
    assert (w, h) == (60, 40)

def test_load_rgba_png_drops_alpha(tmp_path):
    p = tmp_path / "a.png"
    Image.fromarray(np.full((10, 10, 4), 200, np.uint8)).save(p)
    rgb, w, h = load_rgb(p)
    assert rgb.shape == (10, 10, 3)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest python/tests/test_pixels.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'jxl_saliency.pixels'`.

- [ ] **Step 3: Implement `load_rgb`**

```python
# python/jxl_saliency/pixels.py
from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image


def load_rgb(path) -> tuple[np.ndarray, int, int]:
    """Decode `path` to an (H, W, 3) uint8 RGB array. Used only to feed the saliency
    model — pixels are never re-encoded."""
    path = Path(path)
    if path.suffix.lower() == ".jxl":
        arr = _load_jxl(path)
    else:
        arr = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
    h, w = arr.shape[:2]
    return arr, w, h


def _load_jxl(path: Path) -> np.ndarray:
    try:
        import pillow_jxl  # noqa: F401  (registers .jxl with Pillow on import)
        return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
    except ImportError:
        pass
    djxl = os.environ.get("DJXL", "djxl")
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "out.png"
        proc = subprocess.run([djxl, str(path), str(out)], capture_output=True, text=True)
        if proc.returncode != 0 or not out.exists():
            raise RuntimeError(
                f"could not decode {path} with '{djxl}'. Install the JXL extra "
                f"(pip install 'jxl-saliency[jxl]') or a libjxl >=0.12 djxl.\n{proc.stderr}"
            )
        return np.asarray(Image.open(out).convert("RGB"), dtype=np.uint8)
```

Add to `pyproject.toml` under `[project]`:
```toml
dependencies = ["numpy>=1.23", "pillow>=10"]
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest python/tests/test_pixels.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add python/jxl_saliency/pixels.py python/tests/test_pixels.py pyproject.toml
git commit -m "feat: pixels.load_rgb decode-to-RGB for jxl/jpg/png"
```

---

## Task 2: `rank_groups` — saliency → raster-order group ranking

**Files:**
- Create: `python/jxl_saliency/saliency.py`
- Test: `python/tests/test_rank_groups.py`

**Interfaces:**
- Consumes: nothing.
- Produces: `saliency.rank_groups(heatmap: np.ndarray[Hh,Wh], width:int, height:int,
  group_size:int=256) -> list[int]` — group indices (raster order `row*cols+col`) sorted by
  descending mean saliency; ties keep natural order (stable sort). Heatmap is resampled to
  full resolution before averaging.

- [ ] **Step 1: Write the failing test**

```python
# python/tests/test_rank_groups.py
import numpy as np
from jxl_saliency.saliency import rank_groups

def test_hot_bottom_right_group_ranks_first():
    # 512x512 @ 256 -> 2x2 groups, indices [0=TL,1=TR,2=BL,3=BR]
    hm = np.zeros((512, 512))
    hm[256:, 256:] = 1.0  # bottom-right
    order = rank_groups(hm, 512, 512, group_size=256)
    assert order[0] == 3
    assert sorted(order) == [0, 1, 2, 3]

def test_low_res_heatmap_is_resampled():
    # 4x4 heatmap, hot top-left cell, mapped over a 512x512 image
    hm = np.zeros((4, 4))
    hm[0, 0] = 1.0
    order = rank_groups(hm, 512, 512, group_size=256)
    assert order[0] == 0  # top-left group

def test_uniform_heatmap_keeps_natural_order():
    hm = np.ones((512, 512))
    assert rank_groups(hm, 512, 512, 256) == [0, 1, 2, 3]

def test_non_2d_heatmap_raises():
    import pytest
    with pytest.raises(ValueError):
        rank_groups(np.zeros((4, 4, 3)), 512, 512, 256)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest python/tests/test_rank_groups.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'jxl_saliency.saliency'`.

- [ ] **Step 3: Implement `rank_groups` (+ resampler)**

```python
# python/jxl_saliency/saliency.py
from __future__ import annotations

import math
from typing import Protocol, Sequence

import numpy as np


class SaliencyModel(Protocol):
    """Swappable saliency predictor. Returns a 2-D heatmap (any resolution)."""
    def predict(self, rgb: np.ndarray) -> np.ndarray: ...


def _resize_nn(hm: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    if hm.shape == (out_h, out_w):
        return hm
    ys = np.minimum((np.arange(out_h) * hm.shape[0] // out_h), hm.shape[0] - 1)
    xs = np.minimum((np.arange(out_w) * hm.shape[1] // out_w), hm.shape[1] - 1)
    return hm[ys][:, xs]


def rank_groups(heatmap: np.ndarray, width: int, height: int,
                group_size: int = 256) -> list[int]:
    hm = np.asarray(heatmap, dtype=np.float64)
    if hm.ndim != 2:
        raise ValueError("heatmap must be 2-D (H, W)")
    full = _resize_nn(hm, height, width)
    cols = math.ceil(width / group_size)
    rows = math.ceil(height / group_size)
    means = np.empty(rows * cols, dtype=np.float64)
    for gy in range(rows):
        y0, y1 = gy * group_size, min((gy + 1) * group_size, height)
        for gx in range(cols):
            x0, x1 = gx * group_size, min((gx + 1) * group_size, width)
            means[gy * cols + gx] = full[y0:y1, x0:x1].mean()
    # Stable descending sort: highest saliency first, ties keep raster order.
    order = np.argsort(-means, kind="stable")
    return [int(i) for i in order]
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest python/tests/test_rank_groups.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add python/jxl_saliency/saliency.py python/tests/test_rank_groups.py
git commit -m "feat: rank_groups saliency->raster group ranking + SaliencyModel protocol"
```

---

## Task 3: `expected_benefit` — cheap no-op guard score

**Files:**
- Modify: `python/jxl_saliency/saliency.py`
- Test: `python/tests/test_expected_benefit.py`

**Interfaces:**
- Consumes: nothing.
- Produces: `saliency.expected_benefit(order: Sequence[int], num_groups:int,
  top_k:int=8) -> float` in `[0,1]`. Mean natural-scan position of the top-k salient groups,
  normalized by `num_groups-1`. High ⇒ salient groups sit late in natural scan ⇒ reordering
  helps; low ⇒ already-early / near-uniform ⇒ skip.

- [ ] **Step 1: Write the failing test**

```python
# python/tests/test_expected_benefit.py
from jxl_saliency.saliency import expected_benefit

def test_salient_groups_late_high_benefit():
    order = list(range(99, -1, -1))          # most salient = index 99, 98, ...
    assert expected_benefit(order, 100, top_k=8) > 0.9

def test_salient_groups_early_low_benefit():
    order = list(range(100))                  # most salient = index 0, 1, ...
    assert expected_benefit(order, 100, top_k=8) < 0.1

def test_single_group_zero_benefit():
    assert expected_benefit([0], 1) == 0.0

def test_top_k_clamped_to_num_groups():
    assert expected_benefit([1, 0], 2, top_k=8) == 0.5  # mean(1,0)/(2-1)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest python/tests/test_expected_benefit.py -v`
Expected: FAIL — `ImportError: cannot import name 'expected_benefit'`.

- [ ] **Step 3: Implement `expected_benefit`**

```python
# python/jxl_saliency/saliency.py (append)
def expected_benefit(order: Sequence[int], num_groups: int, top_k: int = 8) -> float:
    """Cheap expected-benefit score in [0,1]. Each group's natural scan position equals
    its raster index, so a top-k of high-index groups means the subject loads late in
    natural order and reordering pays off."""
    if num_groups <= 1:
        return 0.0
    k = min(top_k, num_groups)
    mean_pos = sum(order[:k]) / k
    return mean_pos / (num_groups - 1)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest python/tests/test_expected_benefit.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add python/jxl_saliency/saliency.py python/tests/test_expected_benefit.py
git commit -m "feat: expected_benefit no-op guard score"
```

---

## Task 4: DeepGaze IIE adapter (optional ML extra)

**Files:**
- Create: `python/jxl_saliency/models/__init__.py`, `python/jxl_saliency/models/deepgaze.py`
- Modify: `pyproject.toml` (add `[project.optional-dependencies]`)
- Test: `python/tests/test_deepgaze.py`

**Interfaces:**
- Consumes: `saliency.SaliencyModel` (structural).
- Produces: `models.deepgaze.DeepGazeIIE(device:str="cpu")` with
  `.predict(rgb: np.ndarray[H,W,3]) -> np.ndarray[H,W] float64` (fixation density, uniform
  centerbias). Raises a clear `ImportError` if the `deepgaze` extra is missing.

- [ ] **Step 1: Write the failing test**

```python
# python/tests/test_deepgaze.py
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("deepgaze_pytorch")

def test_predict_returns_finite_2d_map():
    from jxl_saliency.models.deepgaze import DeepGazeIIE
    model = DeepGazeIIE(device="cpu")
    rgb = (np.random.default_rng(0).random((256, 256, 3)) * 255).astype(np.uint8)
    hm = model.predict(rgb)
    assert hm.shape == (256, 256)
    assert np.isfinite(hm).all()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest python/tests/test_deepgaze.py -v`
Expected: FAIL if torch+deepgaze installed (module missing); otherwise SKIPPED. Install the
extra to exercise it: `pip install 'jxl-saliency[deepgaze]'`.

- [ ] **Step 3: Implement the adapter**

```python
# python/jxl_saliency/models/__init__.py
```
```python
# python/jxl_saliency/models/deepgaze.py
from __future__ import annotations

import numpy as np


class DeepGazeIIE:
    """DeepGaze IIE fixation-density model. Requires: pip install 'jxl-saliency[deepgaze]'."""

    def __init__(self, device: str = "cpu"):
        try:
            import torch
            import deepgaze_pytorch
        except ImportError as e:
            raise ImportError(
                "DeepGaze IIE needs the ML extra: pip install 'jxl-saliency[deepgaze]'"
            ) from e
        self._torch = torch
        self.device = device
        self.model = deepgaze_pytorch.DeepGazeIIE(pretrained=True).to(device).eval()

    def predict(self, rgb: np.ndarray) -> np.ndarray:
        torch = self._torch
        h, w = rgb.shape[:2]
        # Uniform (zero) centerbias on purpose: we are trying to improve on the center
        # prior, so we do not want to re-inject it into the ranking.
        centerbias = np.zeros((h, w), dtype=np.float32)
        img_t = torch.tensor(
            np.ascontiguousarray(rgb.transpose(2, 0, 1))[None],
            dtype=torch.float32, device=self.device,
        )
        cb_t = torch.tensor(centerbias[None], device=self.device)
        with torch.no_grad():
            log_density = self.model(img_t, cb_t)
        return torch.exp(log_density)[0, 0].cpu().numpy().astype(np.float64)
```

Add to `pyproject.toml`:
```toml
[project.optional-dependencies]
deepgaze = ["torch>=2.1", "deepgaze-pytorch @ git+https://github.com/matthias-k/DeepGaze.git"]
jxl = ["pillow-jxl-plugin>=1.3"]
```

> `deepgaze-pytorch` is not on PyPI; it installs from git. Weights download and cache on
> first `DeepGazeIIE(pretrained=True)` call.

- [ ] **Step 4: Run test to verify it passes**

Run (in an env with the extra): `pip install 'jxl-saliency[deepgaze]' && pytest python/tests/test_deepgaze.py -v`
Expected: PASS. Without the extra: SKIPPED.

- [ ] **Step 5: Commit**

```bash
git add python/jxl_saliency/models pyproject.toml python/tests/test_deepgaze.py
git commit -m "feat: DeepGaze IIE SaliencyModel adapter (optional extra)"
```

---

## Task 5: `reorder_by_saliency` orchestrator

**Files:**
- Create: `python/jxl_saliency/orchestrator.py`
- Modify: `python/jxl_saliency/__init__.py` (export orchestrator API)
- Test: `python/tests/test_orchestrator.py`

**Interfaces:**
- Consumes: `pixels.load_rgb`, `saliency.rank_groups`, `saliency.expected_benefit`,
  Plan 1's `jxl_saliency._reorder.{reorder, num_hf_groups}`.
- Produces:
  - `orchestrator.Status` enum `{REORDERED, NO_BENEFIT, NOT_REORDERABLE}`
  - `orchestrator.ReorderResult(status:Status, num_groups:int, benefit:float)`
  - `orchestrator.UnsupportedGroupSize(RuntimeError)`
  - `orchestrator.reorder_by_saliency(in_path, out_path, *, model:SaliencyModel|None=None,
    device="cpu", group_size=256, dump_map=None, min_benefit=0.15, top_k=8,
    verbose=False) -> ReorderResult`. Builds a DeepGaze model only when `model is None`.

- [ ] **Step 1: Write the failing test**

```python
# python/tests/test_orchestrator.py
from pathlib import Path
import numpy as np
import pytest
from jxl_saliency.orchestrator import reorder_by_saliency, Status

FIX = Path(__file__).parents[2] / "tests" / "fixtures"

class HotCornerModel:
    """Fake SaliencyModel: bottom-right quadrant is salient (a late-scan region)."""
    def predict(self, rgb):
        h, w = rgb.shape[:2]
        hm = np.zeros((h, w))
        hm[h // 2:, w // 2:] = 1.0
        return hm

def test_reorders_and_writes_different_bytes(tmp_path):
    src = FIX / "multigroup_container.jxl"
    out = tmp_path / "out.jxl"
    res = reorder_by_saliency(src, out, model=HotCornerModel(), min_benefit=0.0)
    assert res.status is Status.REORDERED
    assert res.num_groups > 1
    assert out.read_bytes() != src.read_bytes()

def test_no_benefit_copies_through(tmp_path):
    src = FIX / "multigroup_container.jxl"
    out = tmp_path / "out.jxl"
    # Force the guard to trip by demanding an impossibly high benefit.
    res = reorder_by_saliency(src, out, model=HotCornerModel(), min_benefit=1.1)
    assert res.status is Status.NO_BENEFIT
    assert out.read_bytes() == src.read_bytes()

def test_single_group_not_reorderable(tmp_path):
    src = FIX / "single_group.jxl"
    out = tmp_path / "out.jxl"
    res = reorder_by_saliency(src, out, model=HotCornerModel())
    assert res.status is Status.NOT_REORDERABLE
```

- [ ] **Step 2: Run test to verify it fails**

Run: `maturin develop && pytest python/tests/test_orchestrator.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'jxl_saliency.orchestrator'`.

- [ ] **Step 3: Implement the orchestrator**

```python
# python/jxl_saliency/orchestrator.py
from __future__ import annotations

import math
import shutil
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import numpy as np
from PIL import Image

from ._reorder import num_hf_groups, reorder
from .pixels import load_rgb
from .saliency import SaliencyModel, expected_benefit, rank_groups


class Status(str, Enum):
    REORDERED = "reordered"
    NO_BENEFIT = "no_benefit"
    NOT_REORDERABLE = "not_reorderable"


@dataclass
class ReorderResult:
    status: Status
    num_groups: int
    benefit: float


class UnsupportedGroupSize(RuntimeError):
    pass


def _dump_heatmap(heatmap: np.ndarray, path) -> None:
    hm = np.asarray(heatmap, dtype=np.float64)
    lo, hi = float(hm.min()), float(hm.max())
    norm = (hm - lo) / (hi - lo) if hi > lo else np.zeros_like(hm)
    Image.fromarray((norm * 255).astype("uint8")).save(path)


def reorder_by_saliency(in_path, out_path, *, model: SaliencyModel | None = None,
                        device: str = "cpu", group_size: int = 256, dump_map=None,
                        min_benefit: float = 0.15, top_k: int = 8,
                        verbose: bool = False) -> ReorderResult:
    in_path, out_path = Path(in_path), Path(out_path)
    data = in_path.read_bytes()
    n = num_hf_groups(data)
    if n <= 1:
        return ReorderResult(Status.NOT_REORDERABLE, n, 0.0)

    rgb, w, h = load_rgb(in_path)
    if model is None:
        from .models.deepgaze import DeepGazeIIE
        model = DeepGazeIIE(device=device)
    heatmap = model.predict(rgb)
    if dump_map is not None:
        _dump_heatmap(heatmap, dump_map)

    cols, rows = math.ceil(w / group_size), math.ceil(h / group_size)
    if cols * rows != n:
        raise UnsupportedGroupSize(
            f"file reports {n} groups but a {group_size}px grid over {w}x{h} implies "
            f"{cols * rows}; only {group_size}px groups are supported in v1."
        )

    order = rank_groups(heatmap, w, h, group_size)
    benefit = expected_benefit(order, n, top_k)
    if verbose:
        print(f"{in_path}: {n} groups, benefit {benefit:.3f}")
    if benefit < min_benefit:
        shutil.copyfile(in_path, out_path)
        return ReorderResult(Status.NO_BENEFIT, n, benefit)

    out_path.write_bytes(reorder(data, order))
    return ReorderResult(Status.REORDERED, n, benefit)
```

Modify `python/jxl_saliency/__init__.py` (append):
```python
from .orchestrator import ReorderResult, Status, reorder_by_saliency  # noqa: F401
from .pixels import load_rgb  # noqa: F401
from .saliency import expected_benefit, rank_groups  # noqa: F401

__all__ = [
    "reorder", "num_hf_groups", "version",
    "reorder_by_saliency", "ReorderResult", "Status",
    "load_rgb", "rank_groups", "expected_benefit",
]
```

- [ ] **Step 4: Run test to verify it passes**

Run: `maturin develop && pytest python/tests/test_orchestrator.py -v`
Expected: PASS. (`test_reorders_and_writes_different_bytes` exercises Plan 1's real
`reorder`; pixel-identity is already guaranteed by Plan 1's Rust tests.)

- [ ] **Step 5: Commit**

```bash
git add python/jxl_saliency/orchestrator.py python/jxl_saliency/__init__.py python/tests/test_orchestrator.py
git commit -m "feat: reorder_by_saliency orchestrator + public API"
```

---

## Task 6: `jxl-saliency` CLI + golden e2e

**Files:**
- Create: `python/jxl_saliency/cli.py`
- Modify: `pyproject.toml` (`[project.scripts]`)
- Test: `python/tests/test_cli.py`

**Interfaces:**
- Consumes: `orchestrator.{reorder_by_saliency, Status}`, `_reorder.num_hf_groups`.
- Produces: `cli.main(argv:list[str]|None=None) -> int` and console script `jxl-saliency`.
  Also `cli._make_model(name:str, device:str) -> SaliencyModel` — the seam tests monkeypatch
  to inject a fake model. Exit codes: `0` success/no-benefit, `1` not-reorderable, `2` usage.

- [ ] **Step 1: Write the failing test**

```python
# python/tests/test_cli.py
from pathlib import Path
import numpy as np
import jxl_saliency.cli as cli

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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest python/tests/test_cli.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'jxl_saliency.cli'`.

- [ ] **Step 3: Implement the CLI**

```python
# python/jxl_saliency/cli.py
from __future__ import annotations

import argparse
import sys

from ._reorder import num_hf_groups
from .orchestrator import Status, reorder_by_saliency
from .saliency import SaliencyModel


def _make_model(name: str, device: str) -> SaliencyModel:
    if name == "deepgaze2e":
        from .models.deepgaze import DeepGazeIIE
        return DeepGazeIIE(device=device)
    raise ValueError(f"unknown model: {name}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="jxl-saliency",
        description="Losslessly reorder a JPEG XL file's progressive group order by saliency.",
    )
    p.add_argument("input")
    p.add_argument("output", nargs="?", help="output .jxl (omit only with --reorderable-check)")
    p.add_argument("--reorderable-check", action="store_true",
                   help="report whether INPUT can be reordered, then exit")
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--model", default="deepgaze2e", choices=["deepgaze2e"])
    p.add_argument("--dump-map", metavar="PATH", help="write the saliency heatmap as a PNG")
    p.add_argument("--min-benefit", type=float, default=0.15,
                   help="skip reordering below this expected-benefit score (default 0.15)")
    p.add_argument("--verbose", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.reorderable_check:
        n = num_hf_groups(open(args.input, "rb").read())
        if n <= 1:
            print(f"{args.input}: NOT reorderable (single group / non-progressive)")
            return 1
        print(f"{args.input}: reorderable ({n} groups)")
        return 0

    if not args.output:
        print("error: OUTPUT is required unless --reorderable-check", file=sys.stderr)
        return 2

    model = _make_model(args.model, args.device)
    res = reorder_by_saliency(
        args.input, args.output, model=model, device=args.device,
        dump_map=args.dump_map, min_benefit=args.min_benefit, verbose=args.verbose,
    )
    if res.status is Status.NOT_REORDERABLE:
        print(f"{args.input}: not reorderable (single group / non-progressive)", file=sys.stderr)
        return 1
    if res.status is Status.NO_BENEFIT:
        print(f"{args.input}: no meaningful reorder benefit "
              f"(score {res.benefit:.3f}); copied unchanged")
        return 0
    print(f"wrote {args.output}: reordered {res.num_groups} groups (benefit {res.benefit:.3f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

Add to `pyproject.toml`:
```toml
[project.scripts]
jxl-saliency = "jxl_saliency.cli:main"
```

- [ ] **Step 4: Run test to verify it passes**

Run: `maturin develop && pytest python/tests/test_cli.py -v`
Expected: PASS. (The golden e2e injects `HotCornerModel` via the `_make_model` seam, so it
runs without torch.)

- [ ] **Step 5: Commit**

```bash
git add python/jxl_saliency/cli.py pyproject.toml python/tests/test_cli.py
git commit -m "feat: jxl-saliency CLI + golden e2e (fake-model seam)"
```

---

## Task 7: `bench.bytes_until_sharp` — benefit metric

**Files:**
- Create: `python/jxl_saliency/bench.py`
- Test: `python/tests/test_bench.py`

**Interfaces:**
- Consumes: libjxl ≥ 0.12 `djxl` (`$DJXL`) with `--allow_partial_files`.
- Produces:
  - `bench.bytes_until_sharp(file_bytes:bytes, region:tuple[int,int,int,int], steps:int=20,
    target:float=0.90, djxl:str|None=None) -> float` — the byte-prefix fraction at which
    `region`'s edge energy first reaches `target`× its fully-decoded value.
  - `bench.edge_energy(gray: np.ndarray) -> float` (helper, unit-testable without djxl).

- [ ] **Step 1: Write the failing test**

```python
# python/tests/test_bench.py
import shutil
from pathlib import Path
import numpy as np
import pytest
from jxl_saliency import bench

FIX = Path(__file__).parents[2] / "tests" / "fixtures"

def test_edge_energy_flat_is_zero():
    assert bench.edge_energy(np.full((10, 10), 5.0)) == 0.0

def test_edge_energy_detects_an_edge():
    g = np.zeros((10, 10)); g[:, 5:] = 1.0
    assert bench.edge_energy(g) > 0.0

@pytest.mark.skipif(shutil.which("djxl") is None, reason="needs libjxl >=0.12 djxl")
def test_reorder_reaches_sharp_no_later_than_original(tmp_path):
    import numpy as np
    from jxl_saliency.orchestrator import reorder_by_saliency, Status

    class HotCornerModel:
        def predict(self, rgb):
            h, w = rgb.shape[:2]
            hm = np.zeros((h, w)); hm[h // 2:, w // 2:] = 1.0
            return hm

    src = FIX / "multigroup_container.jxl"
    out = tmp_path / "out.jxl"
    res = reorder_by_saliency(src, out, model=HotCornerModel(), min_benefit=0.0)
    assert res.status is Status.REORDERED

    orig = src.read_bytes()
    full = bench._decode_partial(orig)
    if full is None:
        pytest.skip("djxl cannot partial-decode this fixture")
    h, w = full.shape
    region = (w // 2, h // 2, w, h)  # the salient bottom-right quadrant
    f_orig = bench.bytes_until_sharp(orig, region)
    f_reord = bench.bytes_until_sharp(out.read_bytes(), region)
    assert f_reord <= f_orig + 0.05
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest python/tests/test_bench.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'jxl_saliency.bench'`.

- [ ] **Step 3: Implement `bench`**

```python
# python/jxl_saliency/bench.py
from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image


def edge_energy(gray: np.ndarray) -> float:
    gx = np.abs(np.diff(gray, axis=1)).sum()
    gy = np.abs(np.diff(gray, axis=0)).sum()
    return float(gx + gy)


def _decode_partial(data: bytes, djxl: str | None = None) -> np.ndarray | None:
    djxl = djxl or os.environ.get("DJXL", "djxl")
    with tempfile.TemporaryDirectory() as td:
        i, o = Path(td) / "p.jxl", Path(td) / "p.png"
        i.write_bytes(data)
        r = subprocess.run([djxl, "--allow_partial_files", str(i), str(o)],
                           capture_output=True)
        if r.returncode != 0 or not o.exists():
            return None
        return np.asarray(Image.open(o).convert("L"), dtype=np.float64)


def bytes_until_sharp(file_bytes: bytes, region, steps: int = 20, target: float = 0.90,
                      djxl: str | None = None) -> float:
    """Byte-prefix fraction at which `region`=(x0,y0,x1,y1) first reaches `target`x its
    fully-decoded edge energy. Lower = the region sharpens earlier in the byte stream."""
    x0, y0, x1, y1 = region
    full = _decode_partial(file_bytes, djxl)
    if full is None:
        raise RuntimeError("need libjxl >=0.12 djxl with --allow_partial_files")
    full_e = edge_energy(full[y0:y1, x0:x1])
    if full_e == 0.0:
        return 1.0
    n = len(file_bytes)
    for s in range(1, steps + 1):
        frac = s / steps
        img = _decode_partial(file_bytes[: max(1, int(n * frac))], djxl)
        if img is None or img.shape != full.shape:
            continue
        if edge_energy(img[y0:y1, x0:x1]) >= target * full_e:
            return frac
    return 1.0
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest python/tests/test_bench.py -v`
Expected: PASS (edge-energy units always; the `djxl` test PASSES with libjxl ≥ 0.12,
otherwise SKIPPED).

- [ ] **Step 5: Commit**

```bash
git add python/jxl_saliency/bench.py python/tests/test_bench.py
git commit -m "feat: bench.bytes_until_sharp benefit metric"
```

---

## Task 8: Progressive demo harness (manual verification)

**Files:**
- Create: `demo/render_progressive.py`, `demo/index.html`, `demo/README.md`
- Test: `python/tests/test_demo_render.py`

**Interfaces:**
- Consumes: `bench._decode_partial`.
- Produces: `demo.render_progressive.render(file_path, out_dir, steps=12) -> list[Path]` —
  writes `frame_00.png … frame_NN.png` (cumulative byte-prefix decodes) into `out_dir`.

> Rationale: rather than depend on a specific `jxl-oxide-wasm` build, pre-render progressive
> prefixes offline with `djxl --allow_partial_files`; `index.html` is a static slider over
> the frames comparing original vs reordered. This is a **manual-verification** deliverable
> (visual demo), plus one unit test that the renderer emits frames.

- [ ] **Step 1: Write the failing test**

```python
# python/tests/test_demo_render.py
import shutil
from pathlib import Path
import pytest

FIX = Path(__file__).parents[2] / "tests" / "fixtures"

@pytest.mark.skipif(shutil.which("djxl") is None, reason="needs libjxl >=0.12 djxl")
def test_render_emits_frames(tmp_path):
    import sys
    sys.path.insert(0, str(Path(__file__).parents[2] / "demo"))
    from render_progressive import render
    frames = render(FIX / "multigroup_container.jxl", tmp_path, steps=6)
    assert len(frames) >= 1
    assert all(p.exists() for p in frames)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest python/tests/test_demo_render.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'render_progressive'` (or SKIPPED
without djxl).

- [ ] **Step 3: Implement the renderer + viewer + README**

```python
# demo/render_progressive.py
from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from jxl_saliency.bench import _decode_partial  # noqa: E402


def render(file_path, out_dir, steps: int = 12) -> list[Path]:
    data = Path(file_path).read_bytes()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n = len(data)
    frames: list[Path] = []
    for s in range(1, steps + 1):
        gray = _decode_partial(data[: max(1, int(n * s / steps))])
        if gray is None:
            continue
        p = out_dir / f"frame_{s:02d}.png"
        Image.fromarray(gray.astype("uint8")).save(p)
        frames.append(p)
    return frames


if __name__ == "__main__":
    out = render(sys.argv[1], sys.argv[2])
    print(f"wrote {len(out)} frames to {sys.argv[2]}")
```

```html
<!-- demo/index.html -->
<!doctype html>
<meta charset="utf-8">
<title>JXL saliency reorder — progressive comparison</title>
<style>
  body { font-family: system-ui; margin: 2rem; }
  .row { display: flex; gap: 2rem; }
  figure { margin: 0; }
  img { width: 384px; image-rendering: pixelated; border: 1px solid #ccc; }
</style>
<h1>Progressive load: original vs saliency-reordered</h1>
<label>prefix: <input id="s" type="range" min="1" max="12" value="1"></label>
<span id="pct"></span>
<div class="row">
  <figure><figcaption>original</figcaption><img id="a"></figure>
  <figure><figcaption>reordered</figcaption><img id="b"></figure>
</div>
<script>
  const s = document.getElementById('s');
  const set = () => {
    const i = String(s.value).padStart(2, '0');
    document.getElementById('a').src = `orig/frame_${i}.png`;
    document.getElementById('b').src = `reordered/frame_${i}.png`;
    document.getElementById('pct').textContent =
      Math.round((s.value / s.max) * 100) + '% of bytes';
  };
  s.addEventListener('input', set); set();
</script>
```

```markdown
<!-- demo/README.md -->
# Progressive demo

Requires libjxl >=0.12 `djxl`.

```bash
python demo/render_progressive.py in.jxl demo/orig
jxl-saliency in.jxl reordered.jxl
python demo/render_progressive.py reordered.jxl demo/reordered
python -m http.server -d demo   # open http://localhost:8000
```

Drag the slider to compare how the salient region sharpens per byte-prefix.
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest python/tests/test_demo_render.py -v`
Expected: PASS with libjxl ≥ 0.12, else SKIPPED. Then manually verify: render both files,
serve `demo/`, drag the slider — the reordered side sharpens the subject at a lower prefix.

- [ ] **Step 5: Full sweep + commit**

```bash
cargo test --features testutil && maturin develop && pytest python -v
git add demo python/tests/test_demo_render.py
git commit -m "feat: offline progressive demo harness (render + static viewer)"
```

---

## Self-Review

**Spec coverage:**
- Pixel extractor `load_rgb` (spec §1) → Task 1 ✓ (jxl via plugin/djxl; jpg/png via Pillow;
  keeps dims).
- `SaliencyModel` protocol + DeepGaze IIE, weights cached, CPU/GPU (spec §2) → Tasks 2, 4 ✓.
- `rank_groups` average-per-256-group descending (spec §2) → Task 2 ✓; synthetic hot-block
  test ✓.
- No-op guard / expected-benefit (spec §CLI, POC finding #1) → Task 3 + Task 5 ✓.
- `reorder_by_saliency` orchestrator mirroring the CLI (spec §CLI) → Task 5 ✓.
- CLI flags `--reorderable-check`, `--device`, `--model`, `--dump-map`, `--verbose`
  (spec §CLI) → Task 6 ✓ (added `--min-benefit` to expose the guard threshold).
- Error handling: non-reorderable → clear message + non-zero exit (spec §Error handling) →
  Task 6 (exit 1) ✓; unsupported group size → loud `UnsupportedGroupSize` → Task 5 ✓.
- Testing: rank_groups synthetic unit tests, model output not asserted numerically, e2e
  golden on committed fixture, benefit metric = bytes-until-sharp (spec §Testing, POC
  finding #1) → Tasks 2, 4, 6, 7 ✓.
- Decoder pinning: benchmark/demo use libjxl ≥ 0.12 `--allow_partial_files`, skip otherwise
  (spec §Testing, POC finding #2) → Tasks 7, 8 ✓.
- Browser/progressive demo harness (Plan-2 scope) → Task 8 ✓ (offline-rendered to avoid the
  flaky wasm dependency; static viewer).
- Packaging extras `[deepgaze]`, `[jxl]`, base numpy+Pillow (spec §Packaging) → Tasks 1, 4 ✓.

**Deferred from spec, intentionally:** `--reencode` fallback is a spec non-goal (out of
scope). `--model sum` is a future model — the protocol + `_make_model` seam make it a
drop-in without touching other tasks.

**Placeholder scan:** no TBD/TODO; every code step is complete. The DeepGaze centerbias
choice (uniform) is a real decision recorded in-code, not a stub. The demo's manual step is
explicitly a visual verification, gated by a real frame-emission unit test.

**Type consistency:** `SaliencyModel.predict(rgb)->heatmap`, `rank_groups(heatmap, w, h,
group_size)->list[int]`, `expected_benefit(order, num_groups, top_k)->float`,
`ReorderResult(status, num_groups, benefit)`, `Status.{REORDERED,NO_BENEFIT,
NOT_REORDERABLE}`, `reorder_by_saliency(...)->ReorderResult`, `_make_model(name,device)`,
`bytes_until_sharp(file_bytes, region, ...)`, `render(file_path, out_dir, steps)` — used
consistently across Tasks 2/4/5/6/7/8. Group indexing is raster `row*cols+col` in both
`rank_groups` (Task 2) and the group-count guard (Task 5), matching Plan 1's `order`.
```
