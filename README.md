# jxl-saliency

A lossless JPEG XL group reorderer: rewrites a JXL file's table-of-contents
(TOC) so its 256px high-frequency (HF) groups load in a caller-chosen order,
without changing a single decoded pixel.

This crate is the **lossless mechanism only**. It does not decide which
groups are salient — that ranking is produced by Plan 2's saliency layer
(pixel extraction, a `SaliencyModel`, `rank_groups`, the no-op guard, and the
`jxl-saliency` CLI/benchmark). This crate just takes a permutation and
applies it to the codestream safely.

## Build

```bash
python -m venv .venv && source .venv/bin/activate
pip install maturin
maturin develop
```

This builds the Rust extension (`jxl_saliency._reorder`) and installs the
`jxl_saliency` Python package into the active virtualenv in editable mode.

## Quickstart

```python
import jxl_saliency

data = open("a.jxl", "rb").read()

# Number of reorderable 256px HF groups. 1 means "not reorderable"
# (single-group image, animation, or non-VarDCT file).
n = jxl_saliency.num_hf_groups(data)

# `order` is a permutation of 0..n-1 giving the desired PHYSICAL group
# order in the rewritten file. Groups placed earlier in `order` load
# first during progressive decode -- so put your most salient groups
# first.
order = list(reversed(range(n)))
out = jxl_saliency.reorder(data, order)

open("reordered.jxl", "wb").write(out)
```

`jxl_saliency.reorder(data: bytes, order: list[int]) -> bytes` and
`jxl_saliency.num_hf_groups(data: bytes) -> int` are the full public API.

## The lossless guarantee

`decode(reorder(f, order)) == decode(f)`, pixel-for-pixel, for any valid
permutation `order`. This is verified across the fixture corpus (container
and bare codestreams, multi-group and permuted layouts) by round-tripping
through an independent decoder (jxl-oxide) and comparing pixels exactly --
not just re-encoding and hoping.

`reorder` only ever rewrites the TOC (the permutation + group byte offsets)
and physically relocates the corresponding group byte ranges. It never
touches pixel/entropy-coded data.

## Error handling

- If `order` is not a valid permutation of `0..num_hf_groups(data)-1`,
  `reorder` raises `ValueError`.
- If `data` is malformed, not a JXL file, or a JXL file this crate does not
  know how to safely reorder (see Limitations below), `reorder` passes the
  input through **unchanged** rather than raising or corrupting it.

## Limitations

- **Metadata is dropped whenever `reorder` succeeds on a container-wrapped
  multi-group file.** This applies to every successful reorder rewrite --
  including an identity order that leaves the physical group layout
  unchanged -- not only to orders that actually move groups: the output is
  unconditionally rebuilt as a bare signature box plus a single `jxlc`
  codestream box. Any other boxes in the input container -- Exif, XMP,
  thumbnail, or other ancillary metadata -- are **not** carried into the
  output. Pixel data and the codestream itself remain byte-for-byte
  losslessly reconstructible; only non-pixel container metadata is lost.
  Inputs that `reorder` passes through unchanged (unsupported, single-group,
  animation, or malformed) retain their original bytes -- and therefore
  their metadata -- verbatim. Carrying metadata boxes through the rewrite
  path is a possible future enhancement, not implemented here.
- **Only some files are reorderable.** Reordering requires a single-image
  (non-animated), VarDCT-coded JXL with more than one 256px HF group.
  Animations (multiple displayed frames), single-group images, and
  non-VarDCT files are detected and passed through unchanged by both
  `num_hf_groups` (returns 1) and `reorder`.
- **Very large images are not reorderable.** The TOC permutation encoder
  can represent at most 1023 sections (see `toc::max_encodable_sections`;
  derived from the `l <= 10` split-exponent cap the encoder's single-level
  prefix-code table requires). A frame with more than 1023 sections --
  roughly, more than about a thousand 256px HF groups plus DC groups plus
  the fixed `LfGlobal`/`HfGlobal` sections, i.e. an extremely large image --
  is treated as not reorderable: `num_hf_groups` returns 1 and `reorder`
  passes the input through unchanged, exactly like any other unsupported
  structure. No currently-realistic image size hits this limit.
- **Lossless-JPEG-transcoded JXL loses its reconstruction box on reorder.**
  A JXL produced by transcoding a JPEG (`cjxl --lossless_jpeg=1` or
  equivalent) carries a `jbrd` box with the data needed to reconstruct the
  original JPEG bytes exactly. Because `reorder` unconditionally rebuilds
  successful output as a bare signature box plus a single `jxlc` codestream
  box (see the metadata-dropping note above), that `jbrd` box is dropped
  along with any other container metadata. Byte-exact JPEG reconstruction
  is therefore not preserved by `reorder`; pixel-identity of the decoded
  image still holds.
- **The pass-through safety net relies on `panic = "unwind"`.** Malformed
  or unsupported input is made safe via `std::panic::catch_unwind` at the
  Python FFI boundary (see `src/lib.rs`), which only works under Rust's
  default `panic = "unwind"` strategy. A build configured with
  `panic = "abort"` (e.g. via a `Cargo.toml`/profile override) would defeat
  this guard: a panic on malformed input would abort the process instead of
  falling back to the pass-through behavior described above. This crate
  does not set `panic = "abort"` anywhere and depends on callers not doing
  so either.
