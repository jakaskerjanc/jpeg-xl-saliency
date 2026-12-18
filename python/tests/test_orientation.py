"""EXIF/JXL orientation: the saliency model sees the *displayed* (upright)
image, but HF groups are laid out on the *coded* (stored) grid. The heatmap
must be mapped back to coded orientation before ranking groups, or a rotated
photo (most phone photos) gets the wrong groups prioritised."""
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageOps

from jxl_saliency import _reorder, orchestrator
from jxl_saliency.orchestrator import Status, reorder_by_saliency
from jxl_saliency.saliency import to_coded_orientation

import corpus_util as cu

FIX = Path(__file__).parents[2] / "tests" / "fixtures"
needs_tools = pytest.mark.skipif(not cu.tools_available(), reason="needs cjxl and djxl")


def test_orientation_plain_fixtures_is_1():
    for name in ("multigroup_container.jxl", "multigroup_bare.jxl", "single_group.jxl"):
        assert _reorder.orientation((FIX / name).read_bytes()) == 1, name


def test_orientation_garbage_is_1(capfd):
    for data in (b"", b"\x00garbage", b"\xff\x0a", b"\x00\x00\x00\x0cJXL \x0d\x0a\x87\x0a"):
        assert _reorder.orientation(data) == 1
    assert capfd.readouterr().err == ""


@pytest.mark.parametrize("o", range(1, 9))
def test_to_coded_orientation_inverts_exif_display(o):
    # Independent oracle: Pillow's exif_transpose maps stored -> displayed.
    stored = np.arange(3 * 5, dtype=np.uint8).reshape(3, 5)
    im = Image.fromarray(stored)
    exif = Image.Exif()
    exif[0x0112] = o
    im.info["exif"] = exif.tobytes()
    im.getexif()[0x0112] = o
    displayed = np.asarray(ImageOps.exif_transpose(im))
    assert np.array_equal(to_coded_orientation(displayed, o), stored)


@needs_tools
def test_orientation_of_rotated_corpus_image():
    img = next(i for i in cu.load_manifest() if i.exif_orientation != 1)
    assert _reorder.orientation(cu.encode(img, "lossy").read_bytes()) == img.exif_orientation


class DisplayedTopLeft:
    """Salient only in the top-left 256x256 of the image *as displayed*."""
    def predict(self, rgb):
        hm = np.zeros(rgb.shape[:2])
        hm[:256, :256] = 1.0
        return hm


@needs_tools
def test_rotated_file_prioritises_displayed_region(tmp_path, monkeypatch):
    img = next(i for i in cu.load_manifest() if i.exif_orientation == 6)
    src = cu.encode(img, "lossy")
    seen = {}
    real = orchestrator.reorder

    def spy(data, order):
        seen["order"] = list(order)
        return real(data, order)

    monkeypatch.setattr(orchestrator, "reorder", spy)
    res = reorder_by_saliency(src, tmp_path / "o.jxl", model=DisplayedTopLeft(), min_benefit=0.0)
    assert res.status is Status.REORDERED
    # Orientation 6 = displayed is stored rotated 90° clockwise, so the
    # displayed top-left is the stored bottom-left group: last row, column 0.
    cols, rows = -(-img.width // 256), -(-img.height // 256)
    assert seen["order"][0] == (rows - 1) * cols
