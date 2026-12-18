"""Shared helpers for the real-world corpus: manifest, encode modes, a cached
`cjxl` encoder, a `djxl` pixel decoder, and a near-free fake saliency model.

Used by the `corpus` end-to-end test and by `bench/perf.py`.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
CORPUS_DIR = REPO / "tests" / "corpus"
CACHE_DIR = CORPUS_DIR / ".cache"
GROUP = 256

# Inputs are JPEGs: every mode except jpeg_recompress needs --lossless_jpeg=0,
# otherwise cjxl refuses a non-zero distance (or silently transcodes the JPEG).
MODES: dict[str, list[str]] = {
    "lossy": ["-d", "1", "-e", "7", "--lossless_jpeg=0"],
    "lossy_bare": ["-d", "1", "-e", "7", "--lossless_jpeg=0", "--container=0"],
    "centerfirst": ["-d", "1", "-e", "7", "--lossless_jpeg=0", "--group_order=1"],
    "progressive": ["-d", "1", "-e", "7", "--lossless_jpeg=0", "-p"],
    "lossless": ["-d", "0", "-e", "3", "--lossless_jpeg=0"],
    "jpeg_recompress": [],  # cjxl's default for JPEG input: lossless JPEG transcode
}


@dataclass(frozen=True)
class CorpusImage:
    file: Path
    width: int          # stored (pre-EXIF-orientation) dimensions
    height: int
    sha256: str
    slot: str
    exif_orientation: int


def load_manifest() -> list[CorpusImage]:
    entries = json.loads((CORPUS_DIR / "manifest.json").read_text())["images"]
    return [CorpusImage(CORPUS_DIR / e["file"], e["width"], e["height"], e["sha256"],
                        e["slot"], e.get("exif_orientation", 1)) for e in entries]


def tools_available() -> bool:
    return shutil.which("cjxl") is not None and shutil.which("djxl") is not None


@lru_cache(maxsize=1)
def cjxl_version() -> str:
    out = subprocess.run(["cjxl", "--version"], capture_output=True, text=True)
    return (out.stdout or out.stderr).splitlines()[0].strip()


def _cache_path(img: CorpusImage, mode: str) -> Path:
    key = hashlib.sha256(json.dumps([MODES[mode], cjxl_version()]).encode()).hexdigest()[:12]
    return CACHE_DIR / f"{img.sha256[:16]}-{mode}-{key}.jxl"


def encode(img: CorpusImage, mode: str) -> Path:
    """Encode `img` with `cjxl` in `mode`, cached. Writes are atomic: an
    interrupted or failed encode never leaves a file at the cache path."""
    final = _cache_path(img, mode)
    if final.exists():
        return final
    final.parent.mkdir(parents=True, exist_ok=True)
    tmp = final.with_name(f"{final.name}.tmp-{os.getpid()}")
    try:
        subprocess.run(["cjxl", str(img.file), str(tmp), "--quiet", *MODES[mode]],
                       check=True, capture_output=True)
        os.replace(tmp, final)
    finally:
        tmp.unlink(missing_ok=True)
    return final


def encode_all(images, modes, workers: int | None = None) -> dict[tuple[str, str], Path]:
    """Encode every image × mode in parallel; keys are (file stem, mode)."""
    jobs = [(img, m) for img in images for m in modes]
    with ThreadPoolExecutor(max_workers=workers or os.cpu_count()) as ex:
        paths = list(ex.map(lambda j: encode(*j), jobs))
    return {(img.file.stem, m): p for (img, m), p in zip(jobs, paths)}


def decode_pixels(path: Path) -> np.ndarray:
    """Decode a .jxl with `djxl` to a pixel array (via PNM: ~6x faster than PNG
    on large images, identical pixels, PGM for grayscale)."""
    with tempfile.TemporaryDirectory() as d:
        png = Path(d) / "out.pnm"
        subprocess.run(["djxl", str(path), str(png), "--quiet"], check=True, capture_output=True)
        with Image.open(png) as im:
            return np.asarray(im).copy()


def expected_groups(img: CorpusImage) -> int:
    return math.ceil(img.width / GROUP) * math.ceil(img.height / GROUP)


# The TOC permutation encoder (src/toc.rs MAX_L = 10) handles at most
# 2^10 - 1 sections per frame; larger frames are passed through unchanged.
MAX_SECTIONS = 1023
# cjxl -p (libjxl 0.13) writes 3 passes; every other mode here writes 1.
PASSES = {"progressive": 3}


def expected_sections(img: CorpusImage, mode: str) -> int:
    """2 (DC global + AC global) + DC groups (2048 px) + HF groups × passes."""
    dc = math.ceil(img.width / (8 * GROUP)) * math.ceil(img.height / (8 * GROUP))
    return 2 + dc + expected_groups(img) * PASSES.get(mode, 1)


def expected_reorderable(img: CorpusImage, mode: str) -> bool:
    return (mode != "lossless" and max(img.width, img.height) > GROUP
            and expected_sections(img, mode) <= MAX_SECTIONS)


class GaussianFakeModel:
    """Deterministic stand-in for DeepGaze: an off-centre Gaussian at
    (0.7·W, 0.6·H), σ = 0.2·max(W, H). Memoised by input shape, so after the
    first call per shape `predict` costs a dict lookup."""

    def __init__(self):
        self._cache: dict[tuple[int, int], np.ndarray] = {}

    def predict(self, rgb: np.ndarray) -> np.ndarray:
        h, w = rgb.shape[:2]
        hm = self._cache.get((h, w))
        if hm is None:
            s = 0.2 * max(w, h)
            ys = np.exp(-((np.arange(h, dtype=np.float32) - 0.6 * h) ** 2) / (2 * s * s))
            xs = np.exp(-((np.arange(w, dtype=np.float32) - 0.7 * w) ** 2) / (2 * s * s))
            hm = self._cache[(h, w)] = np.outer(ys, xs)
        return hm
