from pathlib import Path
import subprocess
import shutil
import pytest
from jxl_saliency import _reorder

FIX = Path(__file__).parents[2] / "tests" / "fixtures"


def test_reorder_returns_decodable_bytes_and_changes_layout():
    data = (FIX / "multigroup_container.jxl").read_bytes()
    n = _reorder.num_hf_groups(data)
    ident = _reorder.reorder(data, list(range(n)))
    moved = _reorder.reorder(data, list(range(n))[::-1])
    assert isinstance(moved, (bytes, bytearray))
    assert ident != moved
    # pixel identity verified in rust; here assert djxl decodes both if available
    if shutil.which("djxl"):
        for i, b in enumerate((ident, moved)):
            tmp = FIX / f"_tmp_{i}.jxl"
            tmp.write_bytes(b)
            r = subprocess.run(
                ["djxl", str(tmp), str(FIX / f"_tmp_{i}.ppm")],
                capture_output=True,
            )
            tmp.unlink(missing_ok=True)
            (FIX / f"_tmp_{i}.ppm").unlink(missing_ok=True)
            assert r.returncode == 0


def test_single_group_passes_through_unchanged():
    data = (FIX / "single_group.jxl").read_bytes()
    n = _reorder.num_hf_groups(data)  # 1 -> not reorderable
    out = _reorder.reorder(data, list(range(max(n, 1))))
    assert out == data


def test_bad_order_raises():
    data = (FIX / "multigroup_container.jxl").read_bytes()
    with pytest.raises(ValueError):
        _reorder.reorder(data, [0, 0, 1])  # not a permutation


def test_malformed_bytes_pass_through():
    data = b"not a jxl file at all"
    out = _reorder.reorder(data, [0])
    assert out == data


JPEG_FIX = FIX / "metadata_jpeg.jxl"


@pytest.mark.skipif(shutil.which("djxl") is None, reason="needs libjxl >=0.13 djxl")
def test_jpeg_reconstruction_survives_reorder(tmp_path):
    """Issue #3: a JXL transcoded losslessly from a JPEG (`jbrd` box) must
    still give back the original JPEG byte-for-byte after reordering."""
    data = JPEG_FIX.read_bytes()
    n = _reorder.num_hf_groups(data)
    assert n > 1
    out = _reorder.reorder(data, list(range(n))[::-1])
    assert out != data
    src = tmp_path / "re.jxl"
    src.write_bytes(out)
    jpg = tmp_path / "re.jpg"
    subprocess.run(["djxl", str(src), str(jpg), "--quiet"], check=True, capture_output=True)
    assert jpg.read_bytes() == (FIX / "metadata_jpeg.jpg").read_bytes()


@pytest.mark.parametrize("name", ["multigroup_container.jxl", "multigroup_bare.jxl", "metadata_jpeg.jxl"])
def test_identity_order_returns_input_unchanged(name):
    """An order that leaves the section layout as it is must not rewrite the
    file at all (no TOC re-encode, no container rebuild)."""
    data = (FIX / name).read_bytes()
    n = _reorder.num_hf_groups(data)
    assert _reorder.reorder(data, list(range(n))) == data
