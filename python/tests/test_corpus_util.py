import subprocess

import pytest

import corpus_util as cu

pytestmark = pytest.mark.skipif(not cu.tools_available(), reason="needs cjxl and djxl")


@pytest.fixture(scope="module")
def images():
    return cu.load_manifest()


@pytest.fixture
def smallest(images):
    return min(images, key=lambda i: i.width * i.height)


@pytest.fixture
def typical(images):
    return next(i for i in images if i.slot == "typical")


def test_load_manifest(images):
    assert len(images) >= 20
    assert all(i.file.is_file() for i in images)


def test_encode_is_cached(smallest, tmp_path, monkeypatch):
    monkeypatch.setattr(cu, "CACHE_DIR", tmp_path)
    p1 = cu.encode(smallest, "lossy")
    mtime = p1.stat().st_mtime_ns
    p2 = cu.encode(smallest, "lossy")
    assert p1 == p2 and p2.stat().st_mtime_ns == mtime


def test_cache_key_depends_on_flags(smallest, tmp_path, monkeypatch):
    monkeypatch.setattr(cu, "CACHE_DIR", tmp_path)
    p1 = cu.encode(smallest, "lossy")
    monkeypatch.setitem(cu.MODES, "lossy", ["-d", "2", "-e", "7", "--lossless_jpeg=0"])
    assert cu.encode(smallest, "lossy") != p1


def test_encode_cache_is_atomic(smallest, tmp_path, monkeypatch):
    monkeypatch.setattr(cu, "CACHE_DIR", tmp_path)

    def half_then_fail(cmd, **kw):
        out = cmd[2]
        with open(out, "wb") as f:
            f.write(b"\xff\x0a half a file")
        raise subprocess.CalledProcessError(1, cmd)

    monkeypatch.setattr(cu.subprocess, "run", half_then_fail)
    with pytest.raises(subprocess.CalledProcessError):
        cu.encode(smallest, "lossy")
    assert list(tmp_path.iterdir()) == []


def test_decode_pixels_shape(smallest, tmp_path, monkeypatch):
    monkeypatch.setattr(cu, "CACHE_DIR", tmp_path)
    px = cu.decode_pixels(cu.encode(smallest, "lossy"))
    assert {px.shape[0], px.shape[1]} == {smallest.height, smallest.width}


def test_expected_reorderable_table(smallest, typical):
    assert cu.expected_reorderable(smallest, "lossy") is False
    assert cu.expected_reorderable(typical, "lossless") is False
    assert cu.expected_reorderable(typical, "lossy") is True
    assert cu.expected_groups(typical) > 1


def test_fake_model_memoised(smallest):
    import numpy as np
    m = cu.GaussianFakeModel()
    rgb = np.zeros((smallest.height, smallest.width, 3), np.uint8)
    a, b = m.predict(rgb), m.predict(rgb)
    assert a is b
    assert a.shape == (smallest.height, smallest.width)


# Orientation handling is covered end-to-end by
# test_orientation.py::test_rotated_file_prioritises_displayed_region.


def test_expected_reorderable_respects_section_limit(images):
    """The TOC permutation encoder caps a frame at 1023 sections
    (2 + DC groups + groups × passes). cjxl -p writes 3 passes, so large
    progressive images exceed it and are (correctly) passed through."""
    by = {i.file.name[:2]: i for i in images}
    assert cu.expected_sections(by["17"], "progressive") == 2 + 6 + 234 * 3
    assert cu.expected_reorderable(by["17"], "progressive") is True   # 710 sections
    assert cu.expected_reorderable(by["25"], "progressive") is False  # 1265 sections
    assert cu.expected_reorderable(by["23"], "lossy") is True         # 743 sections
