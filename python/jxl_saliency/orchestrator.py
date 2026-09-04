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
    if n <= 1 and dump_map is None:
        return ReorderResult(Status.NOT_REORDERABLE, n, 0.0)

    rgb, w, h = load_rgb(in_path)
    if model is None:
        from .models.deepgaze import DeepGazeIIE
        model = DeepGazeIIE(device=device)
    heatmap = model.predict(rgb)
    if dump_map is not None:
        _dump_heatmap(heatmap, dump_map)
    if n <= 1:
        return ReorderResult(Status.NOT_REORDERABLE, n, 0.0)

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

    out = reorder(data, order)
    out_path.write_bytes(out)
    # `reorder` silently passes the input through on an internal Unsupported,
    # so derive the label from the bytes rather than assuming it reordered.
    status = Status.REORDERED if out != data else Status.NOT_REORDERABLE
    return ReorderResult(status, n, benefit)
