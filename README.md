# jxl-saliency

Make JPEG XL images load the interesting part first.

A progressive JPEG XL file sharpens in 256px groups, normally in raster order
(top-left first). `jxl-saliency` predicts where people look (with the
[DeepGaze IIE](https://github.com/matthias-k/DeepGaze) saliency model) and
rewrites the file's table of contents (TOC) so those groups load first,
without changing a single decoded pixel.

```bash
uvx --find-links https://github.com/jakaskerjanc/jpeg-xl-saliency/releases/expanded_assets/v0.1.0 jxl-saliency photos/ photos-reordered/
```

## Install

Releases are published on GitHub, not PyPI. Each
[release](https://github.com/jakaskerjanc/jpeg-xl-saliency/releases) has
prebuilt wheels for Linux, macOS and Windows on x86_64 and arm64, CPython
3.11–3.14; no Rust toolchain, libjxl or PyTorch needed. Point uv or pip at the
release's assets (replace `v0.1.0` with the release you want):

```bash
REL=https://github.com/jakaskerjanc/jpeg-xl-saliency/releases/expanded_assets/v0.1.0
uvx --find-links $REL jxl-saliency IN OUT          # run it without installing (needs uv)
uv tool install --find-links $REL jxl-saliency     # or install the jxl-saliency command
pip install --find-links $REL jxl-saliency         # or into the current environment
```

On Intel Macs use Python 3.13 or older (add `--python 3.13` to the uv
commands): onnxruntime has no newer Intel-Mac builds.

Without a release, run it straight from the repository (this compiles the
Rust core, so it needs a [Rust toolchain](https://rustup.rs)):

```bash
uvx --from git+https://github.com/jakaskerjanc/jpeg-xl-saliency jxl-saliency IN OUT
```

**First run.** The saliency model is DeepGaze IIE, run with onnxruntime. Its
weights are not part of this package (see [DeepGaze](#deepgaze) below): the
first run downloads them from DeepGaze's GitHub release (about 420 MB, with
progress on stderr), checks their sha256 and prepares the model, about
330 MB, in a cache folder. Later runs start in a few seconds.

| OS | Cache folder |
|---|---|
| Linux | `~/.cache/jxl-saliency` (or `$XDG_CACHE_HOME/jxl-saliency`) |
| macOS | `~/Library/Caches/jxl-saliency` |
| Windows | `%LOCALAPPDATA%\jxl-saliency\Cache` |

Set `JXL_SALIENCY_CACHE` to use another folder. If PyTorch already downloaded
DeepGaze (`~/.cache/torch/hub/checkpoints/deepgaze2e.pth`), that copy is used.

For an NVIDIA GPU, install `onnxruntime-gpu` in place of `onnxruntime` and pass
`--device cuda`.

## Python API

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
`jxl_saliency.num_hf_groups(data: bytes) -> int` are the lossless mechanism.
`jxl_saliency.reorder_by_saliency(in_path, out_path)` is what the command line
runs for each file: predict saliency, rank the groups, reorder (or copy the
file unchanged when reordering would not help).

## Command line

```bash
jxl-saliency in.jxl out.jxl            # one file
jxl-saliency photos/ photos-reordered/ # every .jxl in a folder, one model load
```

Only `.jxl` files are processed (in folder mode, other files are ignored);
convert JPEGs first with `cjxl` (`cjxl photo.jpg photo.jxl` is lossless for
JPEG input). Files that are not reorderable (one 256px group, animations,
lossless/modular files) are reported; folder mode copies them unchanged so the
output folder is complete.

Folder mode loads DeepGaze once, prints one line per file and a summary,
copies files it cannot (or need not) reorder unchanged so the output folder is
complete, and exits 1 if any file failed. It does not recurse into subfolders
and refuses to write into the input folder. `--reorderable-check` and
`--dump-map` (a folder in folder mode) accept folders too. Rotated images
(EXIF/JXL orientation) are handled: the saliency map is mapped back onto the
coded group grid before ranking.

`--json` prints one JSON object per file and then a summary, and nothing else
on stdout (progress and errors go to stderr), so scripts and agents can parse
the result:

```json
{"input": "photos/a.jxl", "output": "out/a.jxl", "status": "reordered", "groups": 64, "benefit": 0.66, "seconds": 4.6, "error": null, "note": null}
{"summary": {"files": 1, "reordered": 1, "copied": 0, "failed": 0, "seconds": 9.8, "model_load_seconds": 5.2}}
```

`status` is `reordered`, `no_benefit` (copied unchanged: the salient groups
already load early), `not_reorderable` (copied unchanged) or `error` (nothing
written, see `error`). Exit status: 0 success, 1 some file failed (or, for a
single file, it is not reorderable), 2 usage error. See [AGENTS.md](AGENTS.md)
for instructions aimed at coding agents.

## The lossless guarantee

`decode(reorder(f, order)) == decode(f)`, pixel-for-pixel, for any valid
permutation `order`. This is verified across the fixture corpus (container
and bare codestreams, multi-group and permuted layouts) by round-tripping
through an independent decoder (jxl-oxide) and comparing pixels exactly --
not just re-encoding and hoping.

`reorder` only ever rewrites the TOC (the permutation + group byte offsets)
and physically relocates the corresponding group byte ranges. It never
touches pixel/entropy-coded data. Before returning, `reorder` re-reads its
own output and checks that every section's bytes match the input's; on any
mismatch it returns the input unchanged. Reordered files are also checked with
jxl-rs, the decoder in Chrome and Firefox, and with `djxl` on the
real-world corpus.

There is no size limit: frames of any number of TOC sections are
reorderable, including large progressive files (`cjxl -p` writes three
passes, so a 25 MP progressive image already has over 1000 sections).

An order that leaves the section layout as it is returns the input
unchanged, byte-for-byte.

## Metadata and JPEG reconstruction

For container files, every box that is not codestream -- Exif, XMP, JUMBF,
`jbrd`, `jxll`, `jxli`, unknown boxes -- is kept byte-for-byte and in its
original order. The codestream boxes keep their layout too: a `jxlc` stays
one `jxlc`, and `jxlp` parts keep their positions and lengths, with the last
part taking up the size change. This matters for files transcoded from JPEG
(`cjxl --lossless_jpeg=1`): libjxl only rebuilds the original JPEG when the
`jbrd` box comes before the codestream frames, which cjxl arranges by
splitting the codestream around it. After a reorder, `djxl out.jxl out.jpg`
still gives back the original JPEG byte-for-byte.

## Error handling

- If `order` is not a valid permutation of `0..num_hf_groups(data)-1`,
  `reorder` raises `ValueError`.
- If `data` is malformed, not a JXL file, or a JXL file this crate does not
  know how to safely reorder (see Limitations below), `reorder` passes the
  input through **unchanged** rather than raising or corrupting it.

## Limitations

- **Only some files are reorderable.** Reordering requires a single-image
  (non-animated), VarDCT-coded JXL with more than one 256px HF group.
  Animations (multiple displayed frames), single-group images, and
  non-VarDCT files are detected and passed through unchanged by both
  `num_hf_groups` (returns 1) and `reorder`.
- **The pass-through safety net relies on `panic = "unwind"`.** Malformed
  or unsupported input is made safe via `std::panic::catch_unwind` at the
  Python FFI boundary (see `src/lib.rs`), which only works under Rust's
  default `panic = "unwind"` strategy. A build configured with
  `panic = "abort"` (e.g. via a `Cargo.toml`/profile override) would defeat
  this guard: a panic on malformed input would abort the process instead of
  falling back to the pass-through behavior described above. This crate
  does not set `panic = "abort"` anywhere and depends on callers not doing
  so either.

## DeepGaze

The saliency model is DeepGaze IIE: A. Linardos, M. Kümmerer, O. Press,
M. Bethge, *Calibrated prediction in and out-of-domain for state-of-the-art
saliency modeling*, ICCV 2021
([arXiv:2105.12441](https://arxiv.org/abs/2105.12441)). Please cite it if you
use this tool in research.

This project's code is MIT-licensed. DeepGaze's code and weights have no
published license (see
[matthias-k/DeepGaze#15](https://github.com/matthias-k/DeepGaze/issues/15)), so
this package does not contain or redistribute them. It ships only the network
structure as an ONNX graph (`python/jxl_saliency/models/deepgaze2e.graph.onnx`,
exported by `tools/export_deepgaze_onnx.py`) and downloads the weights on
your machine from DeepGaze's own release. Check DeepGaze's terms for your use,
in particular commercial use.

The ONNX model matches the original PyTorch model: on corpus photos the top-8
groups agree exactly and the densities differ by under 0.5 % of their total
mass (float32 summation order). `tools/export_deepgaze_onnx.py --check`
repeats that comparison.

## Development

Development uses [uv](https://docs.astral.sh/uv/) and the committed `uv.lock`,
so every contributor gets the same versions of every Python package
(Python 3.13 from `.python-version`, the runtime dependencies, maturin and
pytest), and a [Rust toolchain](https://rustup.rs):

```bash
uv sync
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
| `.venv/bin/python -m pytest -m model` | the real DeepGaze model, incl. a CLI run (downloads the weights once) | ~2 min |
| `.venv/bin/python -m pytest -m corpus` | end-to-end lossless test on the real-world corpus | ~4.5 min (first run ~10 min more, encoding) |
| `PYO3_PYTHON=$PWD/.venv/bin/python cargo test --features testutil` | Rust unit + round-trip tests (jxl-oxide and jxl-rs oracles; one test builds a >1023-section frame with `cjxl`, skipped without it) | ~1 min |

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

CI (`.github/workflows/ci.yml`) runs the Python and Rust tests on Linux, macOS
and Windows, and the `model` tests on Linux.

### The ONNX model

`uv sync --group deepgaze-torch` adds PyTorch and the original
`deepgaze-pytorch` (CPU-only torch, about 1 GB). Then

```bash
.venv/bin/python tools/export_deepgaze_onnx.py           # rewrite the shipped graph + layout
.venv/bin/python tools/export_deepgaze_onnx.py --check   # compare it with PyTorch
```

The export writes `deepgaze2e.graph.onnx` (structure only, every weight an
external tensor) and `deepgaze2e.layout.json` (where each checkpoint tensor
goes in the weights file, plus the sha256 of the checkpoint, the weights and
the graph). `tests/fixtures/gen_legacy_checkpoint.py` regenerates the small
checkpoint fixture for the torch-free reader's tests.

### Releasing

1. Bump `version` in `pyproject.toml` and `Cargo.toml`, commit.
2. Tag and push: `git tag v0.1.0 && git push origin v0.1.0`.

`.github/workflows/release.yml` then builds wheels for Linux, macOS and
Windows (x86_64 and arm64) and an sdist, installs each wheel with
`uv tool install` on its OS and runs the CLI with the real model, and creates
the GitHub Release with the wheels attached. Run the
workflow by hand (Actions → Release → Run workflow) to build and test the
wheels without releasing.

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
power profile, thread count, Python/onnxruntime version, pixel decoder, cjxl/djxl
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
git checkout main && uv sync
.venv/bin/python bench/perf.py run --model fake --out /tmp/before.json
git checkout my-branch && uv sync
.venv/bin/python bench/perf.py run --model fake --out /tmp/after.json
.venv/bin/python bench/perf.py compare /tmp/before.json /tmp/after.json
```

Paste the `compare` table into the pull request description. Commit a new
baseline only when it marks a point worth comparing against later (a release,
a dependency bump).

### Fair runs and heat

Same machine, plugged in, same power profile; between the two runs only check
out the other commit and `uv sync`, so each run uses exactly the
packages its commit's `uv.lock` lists. Run on a clean
tree (commit first) so the recorded commit is what ran.

Laptops throttle under sustained load, which inflates later passes. Each pass
records how long the CPU was throttled and its peak temperature (Linux; read
from `/sys`), and `summary` prints them. If `compare` warns that throttling differs,
re-run with `--cooldown 60` (wait before each pass until the CPU is at or below
60 °C, up to 10 min), close other heavy programs, and let the machine cool
between the two runs.
