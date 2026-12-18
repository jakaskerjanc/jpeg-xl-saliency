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


def to_coded_orientation(hm: np.ndarray, orientation: int) -> np.ndarray:
    """Map a 2-D array from *displayed* orientation back to the *coded*
    (stored) orientation, i.e. undo EXIF/JXL `orientation` (1-8)."""
    if orientation == 1:
        return hm
    if orientation == 2:
        return hm[:, ::-1]
    if orientation == 3:
        return hm[::-1, ::-1]
    if orientation == 4:
        return hm[::-1, :]
    if orientation == 5:
        return hm.T
    if orientation == 6:
        return np.rot90(hm, 1)    # displayed = stored rotated 90° CW
    if orientation == 7:
        return hm[::-1, ::-1].T
    if orientation == 8:
        return np.rot90(hm, -1)   # displayed = stored rotated 90° CCW
    raise ValueError(f"orientation must be 1-8, got {orientation}")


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


def expected_benefit(order: Sequence[int], num_groups: int, top_k: int = 8) -> float:
    """Cheap expected-benefit score in [0,1]. Each group's natural scan position equals
    its raster index, so a top-k of high-index groups means the subject loads late in
    natural order and reordering pays off."""
    if num_groups <= 1:
        return 0.0
    k = min(top_k, num_groups)
    mean_pos = sum(order[:k]) / k
    return mean_pos / (num_groups - 1)
