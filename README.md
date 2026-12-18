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

Requires Python >= 3.11 (3.9/3.10 are end-of-life) and a Rust toolchain.
PyO3 0.30 supports current CPython releases, including 3.15.
Pixels are decoded with `pillow-jxl-plugin`, which installs from wheels on
CPython 3.11–3.14 (Linux, macOS, Windows); on 3.15 pip builds it from source,
which also needs CMake and a C++ compiler and takes a few minutes.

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

## Command line

```bash
jxl-saliency in.jxl out.jxl            # one file
jxl-saliency photos/ photos-reordered/ # every .jxl in a folder, one model load
```

Folder mode loads DeepGaze once, prints one line per file and a summary,
copies files it cannot (or need not) reorder unchanged so the output folder is
complete, and exits 1 if any file failed. It does not recurse into subfolders
and refuses to write into the input folder. `--reorderable-check` and
`--dump-map` (a folder in folder mode) accept folders too. Rotated images
(EXIF/JXL orientation) are handled: the saliency map is mapped back onto the
coded group grid before ranking.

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
  structure. Sections are `2 + DC groups + HF groups × passes`, so the
  limit is reached at roughly 64 MP for a single-pass file but already at
  roughly 25 MP for a progressive one (`cjxl -p` writes 3 passes); the
  corpus test (`pytest -m corpus`) exercises both sides of it.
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

## Testing

Development uses [uv](https://docs.astral.sh/uv/) and the committed `uv.lock`,
so every contributor gets the same versions of every Python package
(Python 3.13 from `.python-version`, CPU-only torch, all extras, maturin and
pytest):

```bash
uv sync --all-extras
```

This creates `.venv` and builds the Rust extension in release mode. Run it again
after pulling or switching branches: it installs exactly what `uv.lock` lists
(removing anything else) and rebuilds the extension when `src/` changes. To change
a dependency, edit `pyproject.toml`, run `uv lock`, and commit both files.
`cjxl`/`djxl` (libjxl) are system tools that `uv.lock` cannot pin; install them
from your OS packages.

| Command | What it runs | Time |
|---|---|---|
| `.venv/bin/python -m pytest` | unit + integration tests, incl. corpus manifest checks | ~1 min |
| `.venv/bin/python -m pytest -m corpus` | end-to-end lossless test on the real-world corpus | ~4.5 min (first run ~10 min more, encoding) |
| `PYO3_PYTHON=$PWD/.venv/bin/python cargo test --features testutil` | Rust unit + round-trip tests (jxl-oxide oracle) | ~3 min |

The **corpus test** (`python/tests/test_corpus.py`) takes the 25 photos in
`tests/corpus/` (see its README: sizes from 200×150 to 45 MP, panoramas, tall
images, group-boundary and odd sizes, grayscale, EXIF-rotated, a 17 MB
original), encodes each with `cjxl` in six modes (lossy, bare codestream,
center-first, progressive, lossless, JPEG recompression), reorders every
reorderable file with reversed, shuffled and saliency orders, decodes with
`djxl` and requires identical pixels. Files that are not reorderable must come
back byte-identical, and whether a file *should* be reorderable is computed up
front, so a silent pass-through cannot pass. Encodes are cached in
`tests/corpus/.cache/` (keyed by image, flags and `cjxl` version). Needs
`cjxl`/`djxl` (libjxl ≥ 0.13) on `PATH`.

## Benchmarking

```bash
.venv/bin/python bench/perf.py run --model fake       # ~5 min, 10 passes
.venv/bin/python bench/perf.py run --model deepgaze   # ~8 min, 5 passes
.venv/bin/python bench/perf.py compare before.json after.json
```

`run` processes the corpus the way a user processes a folder — one model load,
then every image once per pass, in a shuffled order each pass — through the same
code as the CLI's folder mode. `--model fake` replaces DeepGaze with an instant
stand-in so everything *except* the model is measured; `--model deepgaze` is
the real end-to-end cost. Pass 1 is a warm-up: it is kept in the result and
shown as the "cold folder run", but medians and spreads use the later passes.
Results (raw per-file, per-stage timings plus the machine, power profile,
decoder, tool versions, git commit and thermal state) go to `bench/results/`
(gitignored).

`compare A B` prints the median per pass and per stage for both runs and marks a
change `slower`/`faster` only if it exceeds both runs' spread (inter-quartile
range across passes) **and** 5 %. It warns when the two runs differ in machine,
power profile, thread count, Python/torch version, pixel decoder, cjxl/djxl
version, image set or corpus mode; when either run came from a tree with
uncommitted changes (untracked files don't count); and when the two runs were
thermally throttled by amounts more than 1 point apart. Both runs' throttling
and peak temperature are always printed: a laptop that throttles equally in
both runs biases neither (this repo's reference laptop throttles ~6 % under
DeepGaze no matter what).

### Baselines

Reference results live in `bench/baselines/` (committed), named
`<date>-<what>-<model>.json`. To measure a change, run the benchmark on the
branch and compare against the matching baseline, or — better, since baselines
age with the machine and the OS — run both commits back to back:

```bash
git checkout main && uv sync --all-extras
.venv/bin/python bench/perf.py run --model fake --out /tmp/before.json
git checkout my-branch && uv sync --all-extras
.venv/bin/python bench/perf.py run --model fake --out /tmp/after.json
.venv/bin/python bench/perf.py compare /tmp/before.json /tmp/after.json
```

Paste the `compare` table into the pull request description. Commit a new
baseline only when it marks a point worth comparing against later (a release,
a dependency bump).

### Fair runs and heat

Same machine, plugged in, same power profile; between the two runs only check
out the other commit and `uv sync --all-extras`, so each run uses exactly the
packages its commit's `uv.lock` lists. Run on a clean
tree (commit first) so the recorded commit is what ran.

Laptops throttle under sustained load, which inflates later passes. Each pass
records how long the CPU was throttled and its peak temperature (Linux; read
from `/sys`), and `summary` prints them. If `compare` warns that throttling differs,
re-run with `--cooldown 60` (wait before each pass until the CPU is at or below
60 °C, up to 10 min), close other heavy programs, and let the machine cool
between the two runs.
