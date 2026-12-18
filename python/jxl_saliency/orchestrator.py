from __future__ import annotations

import math
import shutil
import time
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import numpy as np
from PIL import Image

from ._reorder import num_hf_groups, orientation, reorder
from .pixels import load_rgb
from .saliency import SaliencyModel, expected_benefit, rank_groups, to_coded_orientation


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


# Pipeline stages timed when `reorder_by_saliency(..., timings={})` is given a dict.
STAGES = ("read", "num_groups", "decode_pixels", "predict", "rank", "benefit",
          "reorder", "write")


@contextmanager
def _stage(timings: dict | None, name: str):
    if timings is None:
        yield
        return
    t0 = time.perf_counter()
    try:
        yield
    finally:
        timings[name] = time.perf_counter() - t0


def _dump_heatmap(heatmap: np.ndarray, path) -> None:
    hm = np.asarray(heatmap, dtype=np.float64)
    lo, hi = float(hm.min()), float(hm.max())
    norm = (hm - lo) / (hi - lo) if hi > lo else np.zeros_like(hm)
    Image.fromarray((norm * 255).astype("uint8")).save(path)


def reorder_by_saliency(in_path, out_path, *, model: SaliencyModel | None = None,
                        device: str = "cpu", group_size: int = 256, dump_map=None,
                        min_benefit: float = 0.15, top_k: int = 8,
                        verbose: bool = False,
                        timings: dict[str, float] | None = None) -> ReorderResult:
    """Reorder one file by saliency. `timings`, if a dict, receives per-stage durations in seconds keyed by
    `STAGES` (stages not reached are absent)."""
    in_path, out_path = Path(in_path), Path(out_path)
    with _stage(timings, "read"):
        data = in_path.read_bytes()
    with _stage(timings, "num_groups"):
        n = num_hf_groups(data)
    if n <= 1 and dump_map is None:
        return ReorderResult(Status.NOT_REORDERABLE, n, 0.0)

    with _stage(timings, "decode_pixels"):
        rgb, w, h = load_rgb(in_path)
    if model is None:
        from .models.deepgaze import DeepGazeIIE
        model = DeepGazeIIE(device=device)
    with _stage(timings, "predict"):
        heatmap = model.predict(rgb)
    if dump_map is not None:
        _dump_heatmap(heatmap, dump_map)
    if n <= 1:
        return ReorderResult(Status.NOT_REORDERABLE, n, 0.0)

    # The model saw the displayed (upright) image; groups live on the coded
    # grid. Undo the header orientation so group indices line up.
    o = orientation(data)
    if o != 1:
        heatmap = to_coded_orientation(np.asarray(heatmap), o)
        if o >= 5:  # 90°/270° variants swap the axes
            w, h = h, w

    cols, rows = math.ceil(w / group_size), math.ceil(h / group_size)
    if cols * rows != n:
        raise UnsupportedGroupSize(
            f"file reports {n} groups but a {group_size}px grid over {w}x{h} implies "
            f"{cols * rows}; only {group_size}px groups are supported in v1."
        )

    with _stage(timings, "rank"):
        order = rank_groups(heatmap, w, h, group_size)
    with _stage(timings, "benefit"):
        benefit = expected_benefit(order, n, top_k)
    if verbose:
        print(f"{in_path}: {n} groups, benefit {benefit:.3f}")
    if benefit < min_benefit:
        with _stage(timings, "write"):
            shutil.copyfile(in_path, out_path)
        return ReorderResult(Status.NO_BENEFIT, n, benefit)

    with _stage(timings, "reorder"):
        out = reorder(data, order)
    with _stage(timings, "write"):
        out_path.write_bytes(out)
    # `reorder` silently passes the input through on an internal Unsupported,
    # so derive the label from the bytes rather than assuming it reordered.
    status = Status.REORDERED if out != data else Status.NOT_REORDERABLE
    return ReorderResult(status, n, benefit)
