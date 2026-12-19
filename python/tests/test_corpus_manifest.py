"""Integrity and coverage checks for the committed real-world corpus.

Cheap (hashing ~50 MB), so this runs in the default suite: it catches a
corrupted/missing corpus file or a manifest that drifted from the images.
"""
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import pytest
from PIL import Image

CORPUS = Path(__file__).parents[2] / "tests" / "corpus"
MANIFEST = CORPUS / "manifest.json"

SLOT_COUNTS = {
    "tiny": 2, "strip": 2, "boundary": 3, "exact": 2, "typical": 5,
    "camera": 3, "tall": 2, "pano": 2, "huge": 2, "odd": 1, "heavy": 1,
}
LICENSE_RE = re.compile(r"^(CC0|Public domain|CC BY( \d\.\d)?|CC BY-SA \d\.\d)$")


@pytest.fixture(scope="module")
def images():
    return json.loads(MANIFEST.read_text(encoding="utf-8"))["images"]


def test_manifest_integrity(images):
    for e in images:
        p = CORPUS / e["file"]
        assert p.is_file(), e["file"]
        data = p.read_bytes()
        assert len(data) == e["bytes"], e["file"]
        assert hashlib.sha256(data).hexdigest() == e["sha256"], e["file"]
        with Image.open(p) as im:
            assert im.size == (e["width"], e["height"]), e["file"]
            assert im.format == "JPEG", e["file"]
            assert im.mode in {"RGB", "L"}, (e["file"], im.mode)


def test_manifest_coverage(images):
    assert len(images) >= 20
    assert Counter(e["slot"] for e in images) == Counter(SLOT_COUNTS)

    def modes():
        for e in images:
            with Image.open(CORPUS / e["file"]) as im:
                yield im.mode

    assert "L" in set(modes()), "need at least one grayscale image"
    wh = [(e["width"], e["height"]) for e in images]
    assert any(e["exif_orientation"] != 1 for e in images), "need an EXIF-rotated image"
    assert any(max(w, h) <= 256 for w, h in wh), "need a single-group image"
    assert any(w % 256 == 1 or h % 256 == 1 for w, h in wh), "need a 1-px edge group"
    assert any(w / h >= 4.5 for w, h in wh), "need a >= 4.5:1 panorama"
    assert any(h / w >= 2.5 for w, h in wh), "need a tall >= 1:2.5 image"
    assert any(w * h >= 25e6 for w, h in wh), "need a >= 25 MP image"
    assert any(w % 2 and h % 2 for w, h in wh), "need odd width and height"
    assert any(e["bytes"] >= 15_000_000 for e in images), "need a >= 15 MB file"


def test_licenses_allowed(images):
    for e in images:
        assert LICENSE_RE.match(e["license"]), (e["file"], e["license"])
    assert sum(e["license"].startswith("CC BY-SA") for e in images) <= 3


def test_corpus_size_budget(images):
    assert sum(e["bytes"] for e in images) <= 60_000_000
