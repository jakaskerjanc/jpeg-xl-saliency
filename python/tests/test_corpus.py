"""End-to-end lossless check on the real-world corpus (opt-in: pytest -m corpus).

Every corpus photo is encoded with cjxl in every MODE, reordered with several
orders, decoded with djxl, and compared pixel-for-pixel against the decode of
the un-reordered file. Whether each file is *expected* to be reorderable is
computed up front, so a silent pass-through can never count as a pass.
"""
import random

import numpy as np
import pytest

from jxl_saliency import num_hf_groups, reorder
from jxl_saliency.orchestrator import Status, reorder_by_saliency

import corpus_util as cu

pytestmark = [
    pytest.mark.corpus,
    pytest.mark.skipif(not cu.tools_available(), reason="needs cjxl and djxl"),
]

IMAGES = cu.load_manifest()


@pytest.fixture(scope="session")
def encoded():
    return cu.encode_all(IMAGES, cu.MODES)


@pytest.mark.parametrize("mode", list(cu.MODES))
@pytest.mark.parametrize("img", IMAGES, ids=lambda i: i.file.stem[:2])
def test_roundtrip(img, mode, encoded, tmp_path):
    src = encoded[(img.file.stem, mode)]
    data = src.read_bytes()
    n = num_hf_groups(data)
    assert (n > 1) == cu.expected_reorderable(img, mode), f"{img.file.name} {mode}: {n} groups"

    if n <= 1:
        assert reorder(data, [0]) == data
        return

    assert n == cu.expected_groups(img)
    ref = cu.decode_pixels(src)
    identity = list(range(n))
    orders = {"reversed": identity[::-1]}
    for seed in range(3):
        o = identity[:]
        random.Random(seed).shuffle(o)
        orders[f"shuffle{seed}"] = o

    for kind, order in orders.items():
        out = tmp_path / f"{kind}.jxl"
        out.write_bytes(reorder(data, order))
        if order != identity:
            assert out.read_bytes() != data, f"{kind}: reorder was a no-op"
        assert np.array_equal(cu.decode_pixels(out), ref), \
            f"{img.file.name} {mode} {kind}: pixels differ after reorder"

    sal = tmp_path / "saliency.jxl"
    res = reorder_by_saliency(src, sal, model=cu.GaussianFakeModel(), min_benefit=0.0)
    assert res.status in (Status.REORDERED, Status.NO_BENEFIT)
    assert np.array_equal(cu.decode_pixels(sal), ref), \
        f"{img.file.name} {mode} saliency order: pixels differ"
