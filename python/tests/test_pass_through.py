"""M3 final-review fix: commit the malformed/adversarial-input pass-through
invariant as a reproducible pytest, instead of relying only on the single
`test_malformed_bytes_pass_through` case in `test_reorder.py`.

Covers: empty input, a bare codestream signature with nothing after it, a
truncated/garbage container box signature, a plausible-looking box header
whose payload is junk, and deterministic random garbage of a few lengths.
For every case: `num_hf_groups` must return >= 1 and never raise, and
`reorder(x, [0])` must return `x` unchanged and never raise -- the "sacred
pass-through invariant" documented in `src/lib.rs`.

This also exercises the M2 final-review fix (no panic-hook-driven stderr
backtrace on malformed input): `capfd` asserts stderr stayed clean across
every case in one pass, so a regression there fails CI even though it
wouldn't otherwise change either function's return value.
"""

import pytest
from jxl_saliency import _reorder

# fmt: off
ADVERSARIAL_INPUTS = {
    "empty": b"",
    "bare_sig_only": b"\xff\x0a",
    "bare_sig_plus_one_byte": b"\xff\x0a\x00",
    "single_null_byte": b"\x00",
    "container_sig_only": b"\x00\x00\x00\x0cJXL \x0d\x0a\x87\x0a",
    "truncated_container_sig": b"\x00\x00\x00\x0cJX",
    "container_sig_plus_junk_jxlc_box": (
        b"\x00\x00\x00\x0cJXL \x0d\x0a\x87\x0a"
        + b"\x00\x00\x00\x10jxlc" + b"\xde\xad\xbe\xef\x00\x11\x22\x33"
    ),
    "container_sig_plus_bad_box_size": (
        b"\x00\x00\x00\x0cJXL \x0d\x0a\x87\x0a"
        + b"\xff\xff\xff\xffzzzz" + b"\x01\x02\x03\x04"
    ),
    "random_garbage_short": bytes((i * 37 + 11) % 256 for i in range(16)),
    "random_garbage_long": bytes((i * 131 + 7) % 256 for i in range(4096)),
    "looks_like_bare_sig_then_garbage": b"\xff\x0a" + bytes(
        (i * 53 + 3) % 256 for i in range(512)
    ),
    "container_box_size_one_no_largesize": (
        b"\x00\x00\x00\x0cJXL \x0d\x0a\x87\x0a"
        + b"\x00\x00\x00\x01jxlc"  # size == 1 signals a 64-bit largesize
        # that follows, but the buffer ends right here -- truncated.
    ),
    # size == 1 + a 64-bit largesize of 0 -> box_end == i, which used to
    # loop forever in the demux (an uncatchable hang, unlike the truncated
    # case above which panics and is caught). Regression guard for the
    # infinite-loop DoS.
    "container_box_largesize_zero": (
        b"\x00\x00\x00\x0cJXL \x0d\x0a\x87\x0a"
        + b"\x00\x00\x00\x01jxlc"
        + b"\x00\x00\x00\x00\x00\x00\x00\x00"  # largesize == 0
    ),
}
# fmt: on


@pytest.mark.parametrize(
    "data", ADVERSARIAL_INPUTS.values(), ids=ADVERSARIAL_INPUTS.keys()
)
def test_num_hf_groups_never_raises_and_is_at_least_one(data, capfd):
    n = _reorder.num_hf_groups(data)
    assert isinstance(n, int)
    assert n >= 1

    captured = capfd.readouterr()
    assert captured.err == "", f"unexpected stderr from num_hf_groups: {captured.err!r}"


@pytest.mark.parametrize(
    "data", ADVERSARIAL_INPUTS.values(), ids=ADVERSARIAL_INPUTS.keys()
)
def test_reorder_passes_malformed_input_through_unchanged(data, capfd):
    out = _reorder.reorder(data, [0])
    assert out == data

    captured = capfd.readouterr()
    assert captured.err == "", f"unexpected stderr from reorder: {captured.err!r}"


def test_single_group_progressive_passes_through_unchanged():
    """Regression (found by the corpus e2e test): a single-group *progressive*
    file has several sections (one per pass), so it parses fine, yet
    num_hf_groups is 1. reorder(x, [0]) used to rebuild the container anyway
    (merging jxlp boxes: 40 bytes shorter). Not-reorderable input must come
    back byte-identical."""
    import corpus_util as cu
    if not cu.tools_available():
        pytest.skip("needs cjxl")
    tiny = next(i for i in cu.load_manifest() if max(i.width, i.height) <= 256)
    data = cu.encode(tiny, "progressive").read_bytes()
    assert _reorder.num_hf_groups(data) == 1
    assert _reorder.reorder(data, [0]) == data
    assert _reorder.reorder(data, []) == data
