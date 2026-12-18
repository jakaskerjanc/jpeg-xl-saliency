from __future__ import annotations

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
    import pillow_jxl  # noqa: F401  (registers .jxl with Pillow on import)
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
