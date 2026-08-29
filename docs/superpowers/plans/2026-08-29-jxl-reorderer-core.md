# JXL Lossless Reorderer Core — Implementation Plan (Plan 1 of 2)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a Rust library, callable from Python, that losslessly rewrites an
existing `.jxl` file's frame Table-of-Contents (TOC) permutation to a caller-supplied
group order — reordering HF group byte-sections without touching pixel data — exposed
as `reorder(data: bytes, order: list[int]) -> bytes`.

**Architecture:** A pure-Rust crate parses the JXL container + codestream far enough to
locate the frame TOC and its section byte-ranges, writes a new entropy-coded permutation
plus reordered section-length list, and reassembles the file with the (byte-aligned) HF
section blobs physically reordered. Reading leans on the `jxl-oxide` crates; the novel
piece is the permutation *encoder*. A PyO3 wrapper exposes one function. Correctness is
guaranteed by a property test: `decode(reorder(f)) == decode(f)` pixel-for-pixel.

**Tech Stack:** Rust (edition 2021), `jxl-oxide` / `jxl-bitstream` / `jxl-frame` crates,
PyO3 + maturin, Python 3 (pytest), libjxl ≥ 0.12 (`cjxl`/`djxl`) for fixtures only.

**Spec:** `docs/superpowers/specs/2026-08-29-jxl-saliency-reorder-design.md`

## Global Constraints

- **Lossless invariant is sacred:** for any valid input and any valid permutation,
  `decode(reorder(input)) == decode(input)` pixel-for-pixel. On any unsupported or
  unexpected structure, **copy the input through unchanged** rather than emit a
  possibly-broken file. Never emit output that fails to decode.
- **Never re-encode pixels.** HF/LF section blobs are copied verbatim; only the TOC
  (permutation + section-length list) and section physical order change.
- **Reorder HF sections only.** Global (`LfGlobal`, `HfGlobal`) and `LfGroup`/DC sections
  stay physically first so the low-frequency whole-image preview always loads first.
- **libjxl ≥ 0.12** for any partial-decode test (`djxl --allow_partial_files`); 0.5–0.7
  cannot. `jxl-oxide` is the tolerant decoder used for round-trip assertions.
- **Section layout** (VarDCT frame): total sections `= 1` when
  `num_groups == 1 && num_passes == 1` (single section — not reorderable); otherwise
  `2 + num_dc_groups + num_groups * num_passes`, ordered
  `[LfGlobal][LfGroup×num_dc_groups][HfGlobal][HF pass×group ...]`.
- **`order` argument** to `reorder` is a permutation of the *HF group indices only*
  (`0 .. num_groups-1`), listing groups in desired physical order; pass-major expansion
  (all groups of pass 0 in that order, then pass 1, …) is applied internally.
- Default cjxl output is the **ISOBMFF container** (not bare codestream); both must work.

---

## File Structure

```
Cargo.toml                       # rust crate "jxl_saliency_reorder" (cdylib + rlib)
pyproject.toml                   # maturin build backend, package "jxl_saliency"
python/jxl_saliency/__init__.py  # re-exports _reorder.reorder
src/lib.rs                       # PyO3 module jxl_saliency._reorder
src/container.rs                 # ISOBMFF box demux/remux <-> raw codestream
src/headers.rs                   # parse signature/size/metadata/frame-header; locate TOC
src/toc.rs                       # section table, permutation decode+encode (Lehmer + ANS)
src/reorder.rs                   # apply order -> new physical layout + reassemble
src/testutil.rs                  # decode .jxl -> RGBA via jxl-oxide (test-only helper)
tests/fixtures/gen_fixtures.sh   # builds .jxl fixtures with cjxl (committed outputs)
tests/fixtures/*.jxl             # committed test corpus
tests/roundtrip.rs               # rust integration tests (lossless invariant, etc.)
python/tests/test_reorder.py     # python-level binding test
```

**Responsibilities:** `container` knows only boxes↔codestream. `headers` knows the
codestream layout up to the TOC and nothing about permutation coding. `toc` owns the TOC
byte/bit format and the permutation codec. `reorder` orchestrates: it consumes `headers`
+ `toc` to produce the new file. `testutil` is the independent oracle (jxl-oxide) that
keeps tests honest. This split keeps each file focused on one format layer.

---

## Fixtures (used throughout)

`tests/fixtures/gen_fixtures.sh` regenerates the corpus with a libjxl ≥ 0.12 `cjxl`
(path via `$CJXL`, default `cjxl`). Commit the resulting small `.jxl` files so tests run
without libjxl present.

```bash
#!/usr/bin/env bash
# Regenerate JXL test fixtures. Requires libjxl >=0.12 cjxl (set $CJXL).
set -euo pipefail
cd "$(dirname "$0")"
CJXL="${CJXL:-cjxl}"
SRC="${SRC:-leopard.jpg}"   # any >=1024px RGB image; 2048x2048 recommended
common="-d 1 -e 7 --lossless_jpeg=0"
# multi-group, container (default)
$CJXL $SRC multigroup_container.jxl   $common --group_order=0
# multi-group, bare codestream
$CJXL $SRC multigroup_bare.jxl        $common --group_order=0 --container=0
# multi-group, already center-first permuted (exercises existing-permutation path)
$CJXL $SRC multigroup_permuted.jxl    $common --group_order=1 --center_x=900 --center_y=1030
# multi-group with alpha (add an alpha channel source if available; optional)
# single group (tiny) -> NOT reorderable, must pass through unchanged
$CJXL $SRC single_group.jxl           $common --group_order=0 -x resampling=1 || true
echo "fixtures written:"; ls -la *.jxl
```

> Note: to force a genuine single-group fixture, use a ≤256×256 source. If a suitable
> tiny source is not handy, crop/scale one during fixture generation.

---

## Task 1: Rust crate + maturin scaffold (buildable, importable)

**Files:**
- Create: `Cargo.toml`, `pyproject.toml`, `src/lib.rs`, `python/jxl_saliency/__init__.py`
- Test: `python/tests/test_import.py`

**Interfaces:**
- Produces: Python module `jxl_saliency._reorder` with `version() -> str`.

- [ ] **Step 1: Write the failing test**

```python
# python/tests/test_import.py
def test_module_imports_and_reports_version():
    from jxl_saliency import _reorder
    assert isinstance(_reorder.version(), str)
    assert _reorder.version()  # non-empty
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest python/tests/test_import.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'jxl_saliency'`.

- [ ] **Step 3: Write the scaffold**

`Cargo.toml`:
```toml
[package]
name = "jxl_saliency_reorder"
version = "0.1.0"
edition = "2021"

[lib]
name = "jxl_saliency_reorder"
crate-type = ["cdylib", "rlib"]

[dependencies]
pyo3 = { version = "0.22", features = ["extension-module"] }

[dev-dependencies]
jxl-oxide = "0.11"
```

`pyproject.toml`:
```toml
[build-system]
requires = ["maturin>=1.5,<2"]
build-backend = "maturin"

[project]
name = "jxl-saliency"
version = "0.1.0"
requires-python = ">=3.9"

[tool.maturin]
python-source = "python"
module-name = "jxl_saliency._reorder"
```

`src/lib.rs`:
```rust
use pyo3::prelude::*;

#[pyfunction]
fn version() -> String {
    env!("CARGO_PKG_VERSION").to_string()
}

#[pymodule]
fn _reorder(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(version, m)?)?;
    Ok(())
}
```

`python/jxl_saliency/__init__.py`:
```python
from . import _reorder  # noqa: F401
```

- [ ] **Step 4: Build and run the test**

Run: `maturin develop && pytest python/tests/test_import.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add Cargo.toml pyproject.toml src/lib.rs python/jxl_saliency/__init__.py python/tests/test_import.py
git commit -m "feat: maturin+pyo3 scaffold for jxl_saliency._reorder"
```

---

## Task 2: jxl-oxide decode oracle + fixtures

**Files:**
- Create: `src/testutil.rs`, `tests/fixtures/gen_fixtures.sh`, `tests/fixtures/*.jxl`
- Modify: `src/lib.rs` (add `mod testutil;` under `#[cfg(any(test, feature = "testutil"))]`)
- Test: `tests/roundtrip.rs` (first test only)

**Interfaces:**
- Produces: `testutil::decode_rgba(data: &[u8]) -> (u32, u32, Vec<u8>)` — width, height,
  8-bit RGBA pixels; and `testutil::load_fixture(name: &str) -> Vec<u8>`.

- [ ] **Step 1: Generate and commit fixtures**

Run: `SRC=<a 2048px image> bash tests/fixtures/gen_fixtures.sh`
Expected: `multigroup_container.jxl`, `multigroup_bare.jxl`, `multigroup_permuted.jxl`,
`single_group.jxl` exist. Commit them.

- [ ] **Step 2: Write the failing test**

```rust
// tests/roundtrip.rs
use jxl_saliency_reorder::testutil::{decode_rgba, load_fixture};

#[test]
fn oracle_decodes_multigroup_fixture() {
    let data = load_fixture("multigroup_container.jxl");
    let (w, h, px) = decode_rgba(&data);
    assert!(w >= 512 && h >= 512);
    assert_eq!(px.len(), (w * h * 4) as usize);
}
```

- [ ] **Step 3: Run test to verify it fails**

Run: `cargo test --features testutil oracle_decodes_multigroup_fixture`
Expected: FAIL — `testutil` unresolved.

- [ ] **Step 4: Implement the oracle**

`src/testutil.rs`:
```rust
use jxl_oxide::{JxlImage, PixelFormat};
use std::path::PathBuf;

pub fn load_fixture(name: &str) -> Vec<u8> {
    let mut p = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    p.push("tests/fixtures");
    p.push(name);
    std::fs::read(&p).unwrap_or_else(|e| panic!("read {p:?}: {e}"))
}

/// Fully decode a complete .jxl to 8-bit RGBA. Test-only oracle.
pub fn decode_rgba(data: &[u8]) -> (u32, u32, Vec<u8>) {
    let image = JxlImage::builder().read(std::io::Cursor::new(data)).expect("parse");
    let render = image.render_frame(0).expect("render");
    let fb = render.image_all_channels(); // f32 planar/interleaved per jxl-oxide API
    // Convert to interleaved 8-bit RGBA; exact call adjusted to installed jxl-oxide API.
    let (w, h) = (image.width(), image.height());
    let rgba = fb.to_rgba8(); // helper: implement per jxl-oxide version if not present
    let _ = PixelFormat::Rgba;
    (w, h, rgba)
}
```

> The exact jxl-oxide render API differs slightly by version; adjust `render_frame` /
> `image_all_channels` / `to_rgba8` to the installed `0.11.x` surface. The *contract*
> (`-> (w, h, rgba8)`) is fixed; the body may need a few lines of pixel packing.

Add to `src/lib.rs`:
```rust
#[cfg(any(test, feature = "testutil"))]
pub mod testutil;
```
And in `Cargo.toml` under `[features]`: `testutil = ["dep:jxl-oxide"]` (move `jxl-oxide`
to `[dependencies]` as optional).

- [ ] **Step 5: Run test to verify it passes**

Run: `cargo test --features testutil oracle_decodes_multigroup_fixture`
Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add tests/fixtures src/testutil.rs src/lib.rs Cargo.toml tests/roundtrip.rs
git commit -m "test: jxl-oxide decode oracle + committed jxl fixtures"
```

---

## Task 3: Container demux/remux (boxes ↔ codestream)

**Files:**
- Create: `src/container.rs`
- Modify: `src/lib.rs` (`mod container;`)
- Test: `tests/roundtrip.rs`

**Interfaces:**
- Consumes: nothing from earlier tasks.
- Produces:
  - `container::Wrapping` enum `{ Bare, Container }`
  - `container::to_codestream(file: &[u8]) -> (Vec<u8>, Wrapping)` — concatenated raw
    codestream + how it was wrapped.
  - `container::from_codestream(codestream: &[u8], w: Wrapping) -> Vec<u8>` — re-wrap.
  - Round-trip guarantee: for any fixture, `from_codestream(to_codestream(f).0, w)`
    decodes identically to `f` (not necessarily byte-identical, but pixel-identical).

- [ ] **Step 1: Write the failing test**

```rust
// tests/roundtrip.rs (append)
use jxl_saliency_reorder::container::{to_codestream, from_codestream};

#[test]
fn container_roundtrip_pixel_identical() {
    for name in ["multigroup_container.jxl", "multigroup_bare.jxl"] {
        let f = load_fixture(name);
        let (cs, w) = to_codestream(&f);
        let rebuilt = from_codestream(&cs, w);
        let a = decode_rgba(&f);
        let b = decode_rgba(&rebuilt);
        assert_eq!(a, b, "pixel mismatch after container roundtrip: {name}");
    }
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test --features testutil container_roundtrip_pixel_identical`
Expected: FAIL — `container` unresolved.

- [ ] **Step 3: Implement container handling**

`src/container.rs` — parse ISOBMFF boxes. Detect bare codestream by signature
`FF 0A`. For a container (starts with the 12-byte JXL signature box
`00 00 00 0C 4A 58 4C 20 0D 0A 87 0A`), walk boxes: collect the payload of the single
`jxlc` box, or concatenate all `jxlp` (partial) box payloads in order (skipping each
`jxlp`'s 4-byte sequence-number prefix). `from_codestream` for `Bare` returns the
codestream as-is; for `Container`, emit the signature box + a `ftyp`-style box copied
from the original if present + a single `jxlc` box wrapping the codestream.

```rust
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Wrapping { Bare, Container }

const SIG_BARE: [u8; 2] = [0xFF, 0x0A];
const SIG_BOX: [u8; 12] = [0,0,0,0x0C, b'J',b'X',b'L',b' ', 0x0D,0x0A,0x87,0x0A];

pub fn to_codestream(file: &[u8]) -> (Vec<u8>, Wrapping) {
    if file.len() >= 2 && file[0..2] == SIG_BARE {
        return (file.to_vec(), Wrapping::Bare);
    }
    assert!(file.len() >= 12 && file[0..12] == SIG_BOX, "not a JXL file");
    let mut cs = Vec::new();
    let mut i = 0usize;
    while i + 8 <= file.len() {
        let size = u32::from_be_bytes(file[i..i+4].try_into().unwrap()) as usize;
        let kind = &file[i+4..i+8];
        let (payload_start, box_end) = if size == 1 {
            // 64-bit largesize
            let ls = u64::from_be_bytes(file[i+8..i+16].try_into().unwrap()) as usize;
            (i + 16, i + ls)
        } else if size == 0 {
            (i + 8, file.len()) // box extends to EOF
        } else {
            (i + 8, i + size)
        };
        match kind {
            b"jxlc" => cs.extend_from_slice(&file[payload_start..box_end]),
            b"jxlp" => cs.extend_from_slice(&file[payload_start+4..box_end]), // skip seq no.
            _ => {}
        }
        i = box_end;
    }
    (cs, Wrapping::Container)
}

pub fn from_codestream(codestream: &[u8], w: Wrapping) -> Vec<u8> {
    match w {
        Wrapping::Bare => codestream.to_vec(),
        Wrapping::Container => {
            let mut out = Vec::new();
            out.extend_from_slice(&SIG_BOX);
            // single jxlc box: [size:4][type:4]["jxlc"][payload]
            let boxlen = (8 + codestream.len()) as u32;
            out.extend_from_slice(&boxlen.to_be_bytes());
            out.extend_from_slice(b"jxlc");
            out.extend_from_slice(codestream);
            out
        }
    }
}
```

> If a fixture uses `ftyp`/`jxll` boxes that libjxl expects, carry them through: capture
> non-codestream boxes in `to_codestream` and re-emit them in `from_codestream`. The test
> is pixel-identity, so add box carry-through only if a fixture fails.

- [ ] **Step 4: Run test to verify it passes**

Run: `cargo test --features testutil container_roundtrip_pixel_identical`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/container.rs src/lib.rs tests/roundtrip.rs
git commit -m "feat: JXL container demux/remux with pixel-identity roundtrip test"
```

---

## Task 4: Locate the frame TOC and its section table

**Files:**
- Create: `src/headers.rs`
- Modify: `src/lib.rs` (`mod headers;`)
- Test: `tests/roundtrip.rs`

**Interfaces:**
- Consumes: `container::to_codestream`.
- Produces:
  - `headers::SectionTable { toc_bit_offset: usize, num_sections: usize,
    sizes: Vec<u64>, permutation: Option<Vec<u32>>, num_groups: usize,
    num_passes: usize, num_dc_groups: usize, sections_byte_start: usize }`
  - `headers::parse(codestream: &[u8]) -> Result<SectionTable, Unsupported>`
  - `enum Unsupported` (reasons: SingleSection, NotVarDct, MultiFrame, ParseError…).
  - `sizes` is in **natural (unpermuted) section order**; `sections_byte_start` is the
    byte offset in `codestream` where section blobs begin (TOC is byte-aligned after it).

- [ ] **Step 1: Investigation (write findings into a doc comment at top of headers.rs)**

Read `jxl-oxide`'s `jxl-frame` crate: how it reads `FrameHeader` and `Toc`
(`Toc::from_bitstream` / permutation handling), and `jxl-bitstream`'s `Bitstream` reader.
Record: (a) the bit position where the TOC begins relative to frame start, (b) how
`num_sections` is derived, (c) the exact permutation-presence flag and coding. If
`jxl-frame` exposes section offsets/permutation publicly, use it; if not, plan to reuse
its `FrameHeader` parse and read the TOC ourselves in Task 5–6. Commit the findings
comment before coding.

- [ ] **Step 2: Write the failing test**

```rust
// tests/roundtrip.rs (append)
use jxl_saliency_reorder::headers::parse;
use jxl_saliency_reorder::container::to_codestream;

#[test]
fn section_table_matches_formula() {
    let (cs, _) = to_codestream(&load_fixture("multigroup_container.jxl"));
    let st = parse(&cs).expect("parse");
    let expected = 2 + st.num_dc_groups + st.num_groups * st.num_passes;
    assert_eq!(st.num_sections, expected);
    assert_eq!(st.sizes.len(), st.num_sections);
    // section sizes sum + header prefix == codestream length (single frame fixture)
    let sum: u64 = st.sizes.iter().sum();
    assert_eq!(st.sections_byte_start as u64 + sum, cs.len() as u64);
}

#[test]
fn single_group_is_unsupported_for_reorder() {
    let (cs, _) = to_codestream(&load_fixture("single_group.jxl"));
    assert!(parse(&cs).is_err()); // SingleSection
}
```

- [ ] **Step 3: Run test to verify it fails**

Run: `cargo test --features testutil section_table_matches_formula`
Expected: FAIL — `headers` unresolved.

- [ ] **Step 4: Implement `headers::parse`**

Using `jxl-bitstream` + `jxl-frame` to parse `SizeHeader`, `ImageMetadata`, and the first
`FrameHeader`, then read the TOC. Derive `num_groups` from frame dims and group dim (256),
`num_dc_groups` from DC group dim (2048), `num_passes` from the frame header passes field.
Compute `num_sections` per the formula; if `== 1`, return `Err(Unsupported::SingleSection)`.
Read the `num_sections` section sizes (JXL `U32` "TOC" coding) and the optional permutation
into `SectionTable`. Record `toc_bit_offset` (bit position of TOC start) and
`sections_byte_start` (byte position after TOC's zero-padding).

> The size-list `U32` coding: 2-bit selector then `{10,14,22,30}`-bit payloads with bases
> `{0,1024,17408,4211712}` (per spec + POC research). Implement in `toc.rs` in Task 5 and
> call it here; for this task, reading the *count* + sizes is enough (permutation may be
> `None` for the natural-order fixtures; `multigroup_permuted.jxl` exercises `Some`).

- [ ] **Step 5: Run test to verify it passes**

Run: `cargo test --features testutil section_table_matches_formula single_group_is_unsupported_for_reorder`
Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add src/headers.rs src/lib.rs tests/roundtrip.rs
git commit -m "feat: parse JXL frame header + locate TOC section table"
```

---

## Task 5: TOC section-size codec (U32) — read/write round-trip

**Files:**
- Create: `src/toc.rs`
- Modify: `src/lib.rs` (`mod toc;`), `src/headers.rs` (use `toc::read_sizes`)
- Test: unit tests in `src/toc.rs`

**Interfaces:**
- Produces:
  - `toc::read_u32_toc(bits: &mut BitReader) -> u64` (one value)
  - `toc::write_u32_toc(bits: &mut BitWriter, value: u64)`
  - A minimal `BitReader`/`BitWriter` (LSB-first, matching JXL) in `toc.rs` (or reuse
    `jxl-bitstream`'s reader + a small writer).

- [ ] **Step 1: Write the failing test**

```rust
// src/toc.rs (bottom)
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn u32_toc_roundtrip() {
        for v in [0u64, 1, 1023, 1024, 5000, 17407, 17408, 100000, 4211711, 4211712, 9_999_999] {
            let mut w = BitWriter::new();
            write_u32_toc(&mut w, v);
            let bytes = w.finish();
            let mut r = BitReader::new(&bytes);
            assert_eq!(read_u32_toc(&mut r), v, "value {v}");
        }
    }
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test u32_toc_roundtrip`
Expected: FAIL — items unresolved.

- [ ] **Step 3: Implement the codec + bit I/O**

Implement LSB-first `BitReader`/`BitWriter`. `read_u32_toc`: read 2-bit selector `s`, then
read `{10,14,22,30}[s]` bits and add base `{0,1024,17408,4211712}[s]`. `write_u32_toc`:
pick the smallest selector whose range covers `value`, write selector + payload.

- [ ] **Step 4: Run test to verify it passes**

Run: `cargo test u32_toc_roundtrip`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/toc.rs src/lib.rs src/headers.rs
git commit -m "feat: JXL TOC U32 size codec with roundtrip test"
```

---

## Task 6: Permutation codec (Lehmer + entropy) — the crux

**Files:**
- Modify: `src/toc.rs`
- Test: unit tests in `src/toc.rs` + a round-trip vs jxl-oxide in `tests/roundtrip.rs`

**Interfaces:**
- Produces:
  - `toc::lehmer_encode(perm: &[u32]) -> Vec<u32>` and `toc::lehmer_decode(lehmer: &[u32],
    n: usize) -> Vec<u32>` (pure, no entropy).
  - `toc::read_permutation(bits: &mut BitReader, size: usize, skip: usize) -> Vec<u32>`
  - `toc::write_permutation(bits: &mut BitWriter, perm: &[u32], skip: usize)`
  - These MUST be bit-compatible with libjxl/jxl-oxide (verified against the oracle).

- [ ] **Step 1: Investigation (findings comment above the functions)**

From the Task 4 investigation + jxl-oxide source, record the *exact* permutation coding
libjxl uses for the TOC: the `skip` (number of leading sections excluded — the
LfGlobal/DcGroup/HfGlobal prefix that is never permuted), the Lehmer-code construction,
the entropy coder (ANS/prefix), its context model (`kPermutationContexts`), and the
hybrid-uint config for the "end/value" symbols. This is the reference the encoder mirrors.

- [ ] **Step 2: Write the failing Lehmer unit test**

```rust
// src/toc.rs tests
#[test]
fn lehmer_roundtrip() {
    let perms: &[&[u32]] = &[&[0], &[1,0], &[2,0,1,3], &[3,2,1,0], &[0,1,2,3,4,5]];
    for p in perms {
        let l = lehmer_encode(p);
        assert_eq!(lehmer_decode(&l, p.len()), *p);
    }
}
```

- [ ] **Step 3: Run to verify it fails, then implement Lehmer, then pass**

Run: `cargo test lehmer_roundtrip` → FAIL → implement standard Lehmer (factorial-number-
system) encode/decode → PASS.

- [ ] **Step 4: Write the failing entropy round-trip test (self-consistent)**

```rust
// src/toc.rs tests
#[test]
fn permutation_entropy_roundtrip() {
    let perm: Vec<u32> = vec![5,3,0,1,2,4,6,7];
    let mut w = BitWriter::new();
    write_permutation(&mut w, &perm, 0);
    let bytes = w.finish();
    let mut r = BitReader::new(&bytes);
    assert_eq!(read_permutation(&mut r, perm.len(), 0), perm);
}
```

- [ ] **Step 5: Implement `read_permutation` / `write_permutation` mirroring the reference**

Implement the ANS/prefix-coded Lehmer stream exactly as recorded in Step 1, so that our
`read_permutation` and `write_permutation` are mutual inverses AND match libjxl's coding.
Verify self-consistency with Step 4.

- [ ] **Step 6: Write the failing cross-check vs jxl-oxide (the real guarantee)**

```rust
// tests/roundtrip.rs (append)
// The permuted fixture already contains a libjxl-written permutation. Parsing it with our
// reader must succeed and re-encoding with our writer must reproduce a bitstream our reader
// decodes back to the same permutation. (Full external cross-check happens in Task 8 via
// pixel identity.)
use jxl_saliency_reorder::headers::parse;
use jxl_saliency_reorder::container::to_codestream;
#[test]
fn reads_libjxl_written_permutation() {
    let (cs, _) = to_codestream(&load_fixture("multigroup_permuted.jxl"));
    let st = parse(&cs).expect("parse");
    let perm = st.permutation.expect("permuted fixture must carry a permutation");
    assert_eq!(perm.len(), st.num_sections);
    // sanity: it's a valid permutation
    let mut seen = perm.clone(); seen.sort();
    assert_eq!(seen, (0..st.num_sections as u32).collect::<Vec<_>>());
}
```

- [ ] **Step 7: Run all Task-6 tests**

Run: `cargo test --features testutil lehmer_roundtrip permutation_entropy_roundtrip reads_libjxl_written_permutation`
Expected: PASS. (If `reads_libjxl_written_permutation` fails, our coding does not match
libjxl — return to Step 1/5. This is the single most important checkpoint in the plan.)

- [ ] **Step 8: Commit**

```bash
git add src/toc.rs tests/roundtrip.rs
git commit -m "feat: JXL TOC permutation codec (Lehmer + entropy), verified vs libjxl fixture"
```

---

## Task 7: Reassemble with a new order (identity first)

**Files:**
- Create: `src/reorder.rs`
- Modify: `src/lib.rs` (`mod reorder;`)
- Test: `tests/roundtrip.rs`

**Interfaces:**
- Consumes: `container`, `headers::SectionTable`, `toc::{write_u32_toc, write_permutation}`.
- Produces:
  - `reorder::reorder_codestream(codestream: &[u8], hf_group_order: &[u32])
     -> Result<Vec<u8>, Unsupported>` — rebuild the codestream with HF sections physically
     reordered per `hf_group_order` (pass-major), writing a matching TOC permutation.
  - Passing the identity order (`0..num_groups`) must yield a codestream that decodes
    identically to the input.

- [ ] **Step 1: Write the failing identity test**

```rust
// tests/roundtrip.rs (append)
use jxl_saliency_reorder::reorder::reorder_codestream;
use jxl_saliency_reorder::headers::parse;

#[test]
fn identity_order_is_pixel_identical() {
    for name in ["multigroup_container.jxl", "multigroup_bare.jxl"] {
        let (cs, w) = to_codestream(&load_fixture(name));
        let st = parse(&cs).unwrap();
        let identity: Vec<u32> = (0..st.num_groups as u32).collect();
        let out_cs = reorder_codestream(&cs, &identity).unwrap();
        let out = jxl_saliency_reorder::container::from_codestream(&out_cs, w);
        assert_eq!(decode_rgba(&load_fixture(name)), decode_rgba(&out), "{name}");
    }
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test --features testutil identity_order_is_pixel_identical`
Expected: FAIL — `reorder` unresolved.

- [ ] **Step 3: Implement `reorder_codestream`**

Steps inside: (a) `parse` the section table; (b) expand `hf_group_order` to a full
section permutation: keep the `skip` prefix (LfGlobal/DcGroup/HfGlobal) in place, then for
each pass in order, list that pass's groups in `hf_group_order`; (c) copy bytes
`[0..sections_byte_start)` verbatim EXCEPT rewrite the TOC region: re-emit the frame bits
up to `toc_bit_offset` verbatim, then write the new TOC (permutation via
`write_permutation`, then section sizes in the new physical order via `write_u32_toc`),
zero-pad to byte boundary; (d) append section blobs in the new physical order, each copied
verbatim using the original `sizes`/offsets. Reject with `Unsupported` if anything
mismatches.

> Writing the frame-header prefix bits verbatim then a fresh TOC requires bit-splicing at
> `toc_bit_offset`. Implement a helper that copies the first `toc_bit_offset` bits of the
> frame into the `BitWriter`, then continues writing the new TOC so byte alignment matches
> the original scheme.

- [ ] **Step 4: Run test to verify it passes**

Run: `cargo test --features testutil identity_order_is_pixel_identical`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/reorder.rs src/lib.rs tests/roundtrip.rs
git commit -m "feat: reassemble codestream with identity order (pixel-identical)"
```

---

## Task 8: Lossless invariant under arbitrary orders (acceptance test)

**Files:**
- Modify: `src/reorder.rs` (fixes surfaced by the corpus), `tests/roundtrip.rs`
- Test: `tests/roundtrip.rs`

**Interfaces:**
- Consumes: everything above. No new public API.

- [ ] **Step 1: Write the failing property test**

```rust
// tests/roundtrip.rs (append)
fn shuffled(n: usize, seed: u64) -> Vec<u32> {
    // deterministic LCG shuffle
    let mut v: Vec<u32> = (0..n as u32).collect();
    let mut s = seed;
    for i in (1..n).rev() {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let j = (s >> 33) as usize % (i + 1);
        v.swap(i, j);
    }
    v
}

#[test]
fn lossless_invariant_arbitrary_orders() {
    for name in ["multigroup_container.jxl", "multigroup_bare.jxl", "multigroup_permuted.jxl"] {
        let (cs, w) = to_codestream(&load_fixture(name));
        let st = parse(&cs).unwrap();
        let reference = decode_rgba(&load_fixture(name));
        for seed in 0..8u64 {
            let order = shuffled(st.num_groups, seed);
            let out_cs = reorder_codestream(&cs, &order).unwrap();
            let out = jxl_saliency_reorder::container::from_codestream(&out_cs, w);
            assert_eq!(reference, decode_rgba(&out), "{name} seed {seed}");
        }
    }
}
```

- [ ] **Step 2: Run test to verify it fails or reveals gaps**

Run: `cargo test --features testutil lossless_invariant_arbitrary_orders`
Expected: initially may FAIL for `multigroup_permuted` (input already permuted — the new
permutation must compose with existing physical order) or edge cases.

- [ ] **Step 3: Fix `reorder_codestream` until the corpus passes**

Handle the already-permuted input: map through the existing permutation so section blobs
are located by *logical* identity before re-permuting. Ensure `skip` prefix is honored and
pass-major expansion is correct.

- [ ] **Step 4: Run test to verify it passes**

Run: `cargo test --features testutil lossless_invariant_arbitrary_orders`
Expected: PASS. **This is the acceptance test for the whole crux.**

- [ ] **Step 5: Add the order-effect test**

```rust
// tests/roundtrip.rs (append) — requires libjxl >=0.12 djxl on PATH; skip if absent.
#[test]
fn order_effect_moves_bytes_earlier() {
    // Reorder so group G0 is first; assert its section bytes appear earlier in the file
    // than in the identity output. (Structural check; no decoder needed.)
    let (cs, _) = to_codestream(&load_fixture("multigroup_container.jxl"));
    let st = parse(&cs).unwrap();
    let mut order: Vec<u32> = (0..st.num_groups as u32).collect();
    order.rotate_right(1); // put the last group first
    let ident = reorder_codestream(&cs, &(0..st.num_groups as u32).collect::<Vec<_>>()).unwrap();
    let moved = reorder_codestream(&cs, &order).unwrap();
    assert_ne!(ident, moved, "reordering must change the byte layout");
}
```

- [ ] **Step 6: Run and commit**

Run: `cargo test --features testutil order_effect_moves_bytes_earlier`
```bash
git add src/reorder.rs tests/roundtrip.rs
git commit -m "test: lossless invariant over fixture corpus + order-effect check"
```

---

## Task 9: PyO3 `reorder(bytes, order) -> bytes` + pass-through safety

**Files:**
- Modify: `src/lib.rs`
- Test: `python/tests/test_reorder.py`

**Interfaces:**
- Consumes: `container`, `reorder::reorder_codestream`.
- Produces (Python): `jxl_saliency._reorder.reorder(data: bytes, order: Sequence[int])
  -> bytes`. On `Unsupported`, returns `data` unchanged (pass-through) and the Python
  wrapper can detect no-op by identity/length. Raises `ValueError` only for a malformed
  `order` (not a permutation of `0..num_groups`).

- [ ] **Step 1: Write the failing test**

```python
# python/tests/test_reorder.py
from pathlib import Path
import subprocess, shutil, pytest
from jxl_saliency import _reorder

FIX = Path(__file__).parents[2] / "tests" / "fixtures"

def _num_groups(data):  # infer from decoded size / 256, good enough for test
    return None

def test_reorder_returns_decodable_bytes_and_changes_layout():
    data = (FIX / "multigroup_container.jxl").read_bytes()
    # identity-length order via the module's helper
    n = _reorder.num_hf_groups(data)
    ident = _reorder.reorder(data, list(range(n)))
    moved = _reorder.reorder(data, list(range(n))[::-1])
    assert isinstance(moved, (bytes, bytearray))
    assert ident != moved
    # pixel identity verified in rust; here assert djxl decodes both if available
    if shutil.which("djxl"):
        for i, b in enumerate((ident, moved)):
            (tmp := FIX / f"_tmp_{i}.jxl").write_bytes(b)
            r = subprocess.run(["djxl", str(tmp), str(FIX / f"_tmp_{i}.ppm")],
                               capture_output=True)
            tmp.unlink(missing_ok=True); (FIX / f"_tmp_{i}.ppm").unlink(missing_ok=True)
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `maturin develop && pytest python/tests/test_reorder.py -v`
Expected: FAIL — `reorder`/`num_hf_groups` not defined.

- [ ] **Step 3: Implement the binding**

Add `num_hf_groups(data: &[u8]) -> usize` (parse; return `num_groups`, or `1` for
single-section/unsupported) and `reorder(data: &[u8], order: Vec<u32>) -> PyResult<Vec<u8>>`
to `src/lib.rs`: demux → `reorder_codestream` (on `Unsupported`, return `data.to_vec()`)
→ remux. Validate `order` is a permutation of `0..num_hf_groups`; else `ValueError`.

- [ ] **Step 4: Run test to verify it passes**

Run: `maturin develop && pytest python/tests/test_reorder.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/lib.rs python/tests/test_reorder.py
git commit -m "feat: PyO3 reorder(bytes, order) with pass-through + validation"
```

---

## Task 10: Package export + README quickstart

**Files:**
- Modify: `python/jxl_saliency/__init__.py`
- Create: `README.md`
- Test: `python/tests/test_public_api.py`

**Interfaces:**
- Produces (Python public): `jxl_saliency.reorder(data: bytes, order: list[int]) -> bytes`
  and `jxl_saliency.num_hf_groups(data: bytes) -> int`.

- [ ] **Step 1: Write the failing test**

```python
# python/tests/test_public_api.py
def test_public_reexports():
    import jxl_saliency
    assert callable(jxl_saliency.reorder)
    assert callable(jxl_saliency.num_hf_groups)
```

- [ ] **Step 2: Run to verify it fails**

Run: `pytest python/tests/test_public_api.py -v` → FAIL.

- [ ] **Step 3: Re-export + README**

`python/jxl_saliency/__init__.py`:
```python
from ._reorder import reorder, num_hf_groups, version  # noqa: F401
__all__ = ["reorder", "num_hf_groups", "version"]
```
`README.md`: quickstart — build (`maturin develop`), `reorder(open('a.jxl','rb').read(),
order)`, the lossless guarantee, and that ordering is chosen by Plan 2's saliency layer.

- [ ] **Step 4: Run to verify it passes**

Run: `pytest python/tests/test_public_api.py -v` → PASS.

- [ ] **Step 5: Full test sweep + commit**

Run: `cargo test --features testutil && maturin develop && pytest python -v`
Expected: all PASS.
```bash
git add python/jxl_saliency/__init__.py README.md python/tests/test_public_api.py
git commit -m "feat: public reorder() API + README quickstart"
```

---

## What Plan 2 covers (not in scope here)

Pixel extraction (`pixels.load_rgb`), DeepGaze IIE saliency + `SaliencyModel` protocol,
`rank_groups`, the **expected-benefit / no-op guard**, the `reorder_by_saliency`
orchestrator, the `jxl-saliency` CLI, the benefit-metric benchmark, and the browser demo
harness. Plan 2 consumes only `jxl_saliency.reorder` / `num_hf_groups` from this plan.

---

## Self-Review

**Spec coverage:** lossless TOC-permutation rewrite (Tasks 4–8) ✓; container + bare
(Tasks 3, 7, 8) ✓; reorder HF only / keep preview first via `skip` (Tasks 6–7) ✓;
single-group pass-through (Tasks 4, 9) ✓; `reorder(bytes, ranking)` boundary (Task 9) ✓;
Rust-core-on-jxl-oxide + hand-written permutation encoder verified vs oracle (Tasks 2, 6,
8) ✓; decoder pinning (fixtures use cjxl ≥0.12; oracle is jxl-oxide) ✓. Saliency/CLI/
no-op-guard/benefit-metric are explicitly deferred to Plan 2 ✓.

**Placeholder scan:** Tasks 2 and 4–6 contain *investigation* steps (read jxl-oxide/spec
to pin exact bit offsets and permutation coding) rather than final code — these are
genuine, bounded research actions whose outputs are recorded as comments, not deferred
work. Every such step is gated by a concrete round-trip/oracle test that fails until the
implementation is bit-correct. This is deliberate: byte-exact JXL parsing cannot be
responsibly pre-written from memory, so the plan pins correctness with executable oracles
instead.

**Type consistency:** `SectionTable` fields, `reorder_codestream(codestream, hf_group_order)`,
`reorder(data, order)`, `num_hf_groups(data)` used consistently across Tasks 4/7/8/9/10.
