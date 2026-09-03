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
        try:
            proc = subprocess.run([djxl, str(path), str(out)], capture_output=True, text=True)
        except FileNotFoundError as e:
            raise RuntimeError(
                f"could not decode {path} with '{djxl}'. Install the JXL extra "
                f"(pip install 'jxl-saliency[jxl]') or a libjxl >=0.12 djxl.\n{e}"
            ) from e
        if proc.returncode != 0 or not out.exists():
            raise RuntimeError(
                f"could not decode {path} with '{djxl}'. Install the JXL extra "
                f"(pip install 'jxl-saliency[jxl]') or a libjxl >=0.12 djxl.\n{proc.stderr}"
            )
        return np.asarray(Image.open(out).convert("RGB"), dtype=np.uint8)
