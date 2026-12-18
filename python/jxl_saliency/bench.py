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
        try:
            r = subprocess.run([djxl, "--allow_partial_files", str(i), str(o)],
                               capture_output=True)
        except (FileNotFoundError, OSError):
            return None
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
        raise RuntimeError("need libjxl >=0.13 djxl with --allow_partial_files")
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
