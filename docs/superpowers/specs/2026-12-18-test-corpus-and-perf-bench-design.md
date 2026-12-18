# Real-World Test Corpus + Performance Benchmark — Design

**Date:** 2026-12-18
**Status:** Approved 2026-12-18, pending implementation plan

## Why

Every reorder test today runs on one photo (a 2048×2048 leopard), encoded one
way (`cjxl -d 3 -e 7`). Three of the five fixtures are that photo, a fourth is
a crop of it, and the fifth is a 64×64 synthetic animation. Nothing exercises
non-square images, sizes that are not multiples of 256 (partial edge groups),
very large images, or other encoder modes. The goal is confidence that the
reorder is lossless on the kind of images people actually have.

Separately, there is no way to tell whether a change made the tool slower. We
want a benchmark that is run before and after a big change and compared.

## Goals

1. **A committed corpus of ≥ 20 real-world photos** of varied dimensions,
   resolutions, file sizes and aspect ratios.
2. **An end-to-end test** that encodes every photo to JPEG XL, reorders it,
   decodes it, and proves the pixels are identical to the un-reordered decode.
3. **A performance benchmark** that runs the real pipeline over the corpus as a
   folder, with the real DeepGaze model and with a fake model, records results
   to a file, and compares two result files.
4. **A CLI folder mode** (`jxl-saliency IN_DIR OUT_DIR`) that loads the model
   once and processes every `.jxl` in a folder. The benchmark drives the same
   library code, so it times exactly what users run.

## Non-goals

- Recursing into subfolders in the CLI folder mode (v1 is one folder level).
- CI. (There is none today; adding it is a separate change.)
- Moving the existing Rust `jxl-oxide` round-trip tests onto the corpus.
- GPU benchmarking as a default. `--device cuda` is supported but the machine's
  installed torch is CPU-only.

## Anti-goals (would make this a failure even if it works)

- A corpus that depends on an external host at test time. Images are committed.
- A test that passes because the reorder silently passed the file through.
  Every case asserts whether it *expected* a reorder.
- Benchmark numbers that look better than what a user experiences (e.g. hammering
  one image in a warm loop).
- Making the default `pytest` run take minutes.

## Constraints and facts found during design

- `cjxl` / `djxl` are libjxl 0.13 at `/usr/bin`.
- Measured on the leopard (8-core laptop, `performance` profile, on AC, CPU torch
  using 4 threads): `import torch` 1.5 s, DeepGaze load 4.4 s, pixel decode
  0.07 s, **DeepGaze predict ~6 s**, reorder 1 ms. DeepGaze downscales input to
  ≤ 1024 px longest side, so prediction cost is roughly flat above ~1 MP.
- Fake-model pipeline on the leopard, warm: median 633 ms, middle half
  597–678 ms, max 875 ms → run-to-run noise ≈ ±10 % with spikes to +40 %.
- The CLI processes one file per invocation, loading DeepGaze each time.
- Encode-mode survey on the leopard (cjxl 0.13, reorder with reversed order,
  decode with djxl):

  | Mode | cjxl flags | Encode | Groups | Reordered | Pixels equal |
  |---|---|---|---|---|---|
  | lossy | `-d 1 -e 7` | 0.9 s | 64 | yes | yes |
  | lossy, bare codestream | `… --container=0` | 1.1 s | 64 | yes | yes |
  | lossy, center-first input | `… --group_order=1` | 1.2 s | 64 | yes | yes |
  | progressive | `… -p` | 1.5 s | 64 | yes | yes |
  | lossless | `-d 0 -e 3` | 0.5 s | 1 | no (pass-through) | yes |
  | JPEG recompression | (JPEG input, defaults) | 0.2 s | 64 | yes | yes |
  | lossy `-e 9` | | 13.6 s | — | — | (too slow; not used) |

- The Python suite on `main` does not build on the system's Python 3.15 (PyO3
  0.22). Branch `chore/bump-deps-issue-2` fixes this (PyO3 0.30) and fixes the
  `deepgaze` extra (adds `clip`, `einops`). See "Branch and merge order".

## Approaches considered

**A. Python, driven through the real pipeline (chosen).** A pytest corpus test
(opt-in marker) that encodes with `cjxl`, reorders via `jxl_saliency`, decodes
with `djxl`, compares pixels; plus a Python benchmark script. `djxl` is the
decoder real users run; the independent-decoder (`jxl-oxide`) guarantee stays
covered by the existing Rust tests.

**B. Rust integration test on the corpus, decoded by `jxl-oxide`, plus Python
benchmark.** Strongest independence, but `jxl-oxide` is slow in debug builds
(the current 3-fixture test takes 130 s), so 24 images × several modes would
take very long. Benchmark would still be Python, since DeepGaze is Python.

**C. Both.** Maximum checking, two harnesses to maintain.

The user chose A.

## Design

### 1. The corpus — `tests/corpus/`

- **24 JPEG photos**, committed. Total budget ≈ 50 MB; most images ≤ 3 MB.
- **Source:** Wikimedia Commons, Featured/Quality pictures. Licenses limited to
  CC0, Public domain, CC BY (any version); CC BY-SA only if a slot can't be
  filled otherwise. Design-time query found ≈ 700 CC0/PD/CC BY JPEGs to choose
  from.
- **Sizes come from Commons' server-side thumbnails** (`…/thumb/…/<W>px-…`),
  which lets us pick exact widths (including odd ones) from real photos and keep
  files small. Two or three slots use the full-resolution original.
  Wikimedia may restrict thumbnails to a fixed set of standard widths; if a
  needed width is refused, download the original and resize locally with Pillow
  (Lanczos, JPEG quality 92) and record `"resized_locally": true` in the
  manifest.
- Images are 8-bit RGB or grayscale JPEGs (at least one grayscale); no CMYK.
- **Coverage matrix** (the builder picks concrete images to fill it; content
  should vary — people, animals, macro, landscape, night/low-light,
  architecture/text, aerial, busy textures, flat sky):

  | Slot | Target size / shape | Why |
  |---|---|---|
  | 2 | both sides ≤ 256 (e.g. 200×150, 256×171) | single group → must pass through |
  | 2 | one side ≤ 256, other > 256 (e.g. 600×240) | thin strip, few groups |
  | 3 | just over group boundaries (257×…, 513×…, 769×…) | 1-px edge groups |
  | 2 | exact multiples (512×512, 1024×768) | no partial groups |
  | 5 | typical photos 1–4 MP, mixed 3:2 / 4:3 / 16:9 / 2:3 / 3:4 | the common case |
  | 3 | 8–16 MP | camera-sized |
  | 2 | tall extremes (≈ 1:2, ≈ 1:3) | portrait/tall |
  | 2 | panoramas (≈ 3:1 and ≥ 4.5:1) | wide extremes |
  | 2 | ≥ 25 MP originals | large images, memory/time |
  | 1 | odd dimensions both sides (e.g. 1001×667) | rounding paths |
  | 1 | a ≥ 15 MB original JPEG (added at user request; 25 images total) | large file I/O, decode time |

- **`tests/corpus/manifest.json`** — one entry per image: `file`, `width`,
  `height`, `bytes`, `sha256`, `source_page` (Commons file page), `download_url`,
  `author`, `license`, `license_url`, `content` (one or two words), `slot`.
  This is both the attribution record and the integrity check.
- **`tests/corpus/fetch_corpus.py`** — the script used to (re)build the corpus
  from the manifest's URLs: downloads, verifies sha256 (a mismatch is reported,
  not silently accepted), writes files. Uses a generic User-Agent. Not run by
  tests; kept so the corpus can be rebuilt or extended.
- **`tests/corpus/README.md`** — what the corpus is, licensing summary, how to
  add an image.
- The existing `tests/fixtures/` stay as they are.

### 2. Shared encode cache

- Encoded `.jxl` files are produced on demand from corpus JPEGs and cached in
  `tests/corpus/.cache/` (gitignored).
- Cache key: corpus image sha256 + mode name + mode flags + `cjxl --version`
  output. A changed libjxl version therefore re-encodes.
- One helper module (e.g. `python/tests/corpus_util.py`, importable by both the
  test and the benchmark) owns: loading the manifest, the mode table, encoding
  with caching, and decoding with `djxl` to raw pixels.
- Encodes for one run are parallelised across CPU cores (cjxl at `-e 7`).

### 3. End-to-end test — `python/tests/test_corpus.py`

- Marked `@pytest.mark.corpus`. `pyproject.toml` gains pytest config that
  registers the marker and deselects it by default
  (`addopts = "-m 'not corpus'"`); run with `pytest -m corpus`.
- Skips with a clear reason if `cjxl`/`djxl` are missing.
- Parametrised over **image × mode** (24 × 6 = 144 cases), modes as in the
  survey table: `lossy`, `lossy_bare`, `centerfirst`, `progressive`,
  `lossless`, `jpeg_recompress` (the corpus JPEG fed to cjxl directly).
- **Expected reorderability is computed, not observed:** a file is expected to be
  reorderable iff the mode is not `lossless` and the image is > 256 px in at
  least one dimension. The test asserts `num_hf_groups(data) > 1` matches that
  expectation, and also that `num_hf_groups == ceil(w/256) * ceil(h/256)` when
  reorderable.
- **Reorderable case:** for each order in {reversed, 3 seeded random shuffles,
  the order produced by `reorder_by_saliency` with a deterministic fake model}:
  `reorder` → output bytes differ from input → `djxl` decode equals the decode of
  the original, byte-for-byte on the raw pixel buffer (8-bit PPM/PFM as
  appropriate; compare the same output format on both sides).
- **Pass-through case:** `reorder(data, [0])` returns `data` unchanged.
- No DeepGaze in the test — orders come from shuffles and the fake model.
- Target: first run (cold encode cache) under ~10 min; warm runs a few minutes.

### 4. Performance benchmark — `bench/perf.py`

Two subcommands: `run` and `compare`.

**`run`** — `python bench/perf.py run --model {deepgaze,fake} [--passes N]
[--device cpu|cuda] [--threads N] [--out PATH]`

- **Input:** the corpus encoded in `lossy` mode (via the shared cache; encoding
  happens before timing starts and is not measured).
- **Folder run, in one process, through the CLI's folder code:** startup
  (imports + model load) is timed once; then the whole corpus is processed
  **once per pass** by calling `reorder_files` (section 5) with the corpus file
  list in a fresh seeded shuffle per pass (so no image is systematically first
  or warmed by its neighbour). Default passes: **3 for deepgaze, 10 for fake**.
- **Per-stage timing** via a new optional parameter on
  `reorder_by_saliency(…, timings: dict | None = None)` that records
  `perf_counter` durations for: `read`, `num_groups`, `decode_pixels`,
  `predict`, `rank`, `benefit`, `reorder`, `write`. Default `None` → no
  behaviour change. This keeps the benchmark on the exact production path rather
  than a copy of it.
- **Fake model:** returns a heatmap precomputed per image before timing (a
  deterministic off-centre Gaussian at a fixed fraction of the image size), so
  `predict` costs ≈ 0 and the rest of the pipeline is what's measured.
- `min_benefit=0.0` so the reorder stage always runs.
- **Result file** (JSON, default `bench/results/<UTC timestamp>-<short commit>-<model>.json`,
  gitignored): environment (git commit + dirty flag, CPU model, core count,
  torch version & thread count, device, Python / numpy / libjxl versions, power
  profile and AC state on Linux if readable), settings (model, passes, seed),
  startup time, per-pass wall time, and per image × pass × stage raw durations.
  Raw data is kept so summaries can be recomputed later.
- **Console summary:** startup; pass 1 total (the "user ran it on a folder"
  number, cold); median pass total; per-stage median across all images and
  passes; per-image median total with min–max.

**`compare A.json B.json`**

- Warns if environments differ in CPU model, core count, torch threads, device,
  power profile, AC state, model, Python version, or torch version.
- For pass total and each stage: medians of A and B, % change, and a verdict.
  A change is flagged only if it exceeds both runs' spread (inter-quartile range
  of per-pass totals / per-stage per-image medians) **and** 5 %.
- Plain text table; exit code 0 always (it's a report, not a gate).

**Expected cost:** deepgaze ≈ 6 s startup + 3 passes × 24 images × ~6.5 s ≈
8 min; fake ≈ 10 passes × 24 × < 1 s ≈ 3 min.

### 5. CLI folder mode

Agreed behaviour:

```
jxl-saliency photos/ photos-reordered/
  photos/a.jxl: reordered 64 groups (benefit 0.41)
  photos/b.jxl: no benefit (0.08), copied unchanged
  photos/c.jxl: not reorderable, copied unchanged
  photos/d.jxl: ERROR unsupported group size
done: 4 files — 1 reordered, 2 copied, 1 failed (12.3 s, model load 5.9 s)
```

- Input is a directory → folder mode; output is then required and must be a
  directory (created if missing). Input file + output directory, or input
  directory + output file, is a usage error (exit 2).
- Processes `*.jxl` (case-insensitive extension) directly in the folder, sorted
  by name; no recursion; other files ignored. An empty folder prints a notice
  and exits 0.
- Output keeps each file's name. The output folder is always complete:
  not-reorderable and no-benefit files are **copied unchanged** (unlike
  single-file mode, which writes nothing for a not-reorderable input).
- Refuses (exit 2) if the output directory resolves to the input directory.
  Never writes into the input directory.
- A failing file (e.g. `UnsupportedGroupSize`, unreadable/corrupt input that
  raises) is reported and the run continues. Exit 1 if any file failed, else 0.
- `--dump-map DIR` in folder mode writes `<stem>.png` per image into `DIR`.
- `--reorderable-check DIR` reports per file and a count; exit 0 if at least
  one file is reorderable, else 1 (mirrors single-file semantics per file).
- `--min-benefit`, `--device`, `--model`, `--verbose` apply to every file.
- Single-file usage and its exit codes are unchanged.

Library shape (in `orchestrator.py` or a new `batch.py`):

- `reorder_files(paths, out_dir, *, model, dump_dir=None, min_benefit=0.15,
  top_k=8, on_result=None, timings=None) -> list[FileResult]` — processes the
  given files in the given order with one already-loaded model. `FileResult`
  holds path, `Status` or error message, groups, benefit, seconds. `on_result`
  is called after each file (the CLI prints from it). `timings`, if given, is a
  list that receives one per-stage dict per file (see section 4).
- `reorder_folder(in_dir, out_dir, **kw)` — lists/sorts `*.jxl`, validates
  directories, calls `reorder_files`.
- Copy-through for not-reorderable files happens in `reorder_files`, not in
  `reorder_by_saliency`, so single-file behaviour doesn't change.

Tests (fake model, existing fixtures): mixed folder (multigroup, single-group,
a non-`.jxl` file, a corrupt `.jxl`) → statuses, output folder contents,
pass-through bytes identical, exit code 1 due to the corrupt file; same-dir
refusal; empty folder; dump-map dir; model constructed once.

### 6. Other file changes

- `.gitignore`: `tests/corpus/.cache/`, `bench/results/`.
- `pyproject.toml`: `[tool.pytest.ini_options]` with marker registration and
  default deselection. Pillow is already a dependency (needed for PPM read).
- `README.md`: short "Testing" section — default tests, `pytest -m corpus`,
  the benchmark commands.

## Decisions made by Claude (check these)

- 24 images, ≈ 50 MB, Commons thumbnails for most sizes; licenses CC0/PD/CC BY.
- Six encode modes listed above; `-e 7` throughout (`-e 9` is 15× slower).
- Corpus test opt-in via marker; default `pytest` unchanged.
- Benchmark lives in `bench/` at the repo root, not inside the installed package.
- Benchmark result files gitignored; to keep a baseline, copy it somewhere
  committed deliberately.
- New `timings` parameter on `reorder_by_saliency` (the one product-code change).
- Shuffled image order per pass; 3 / 10 passes defaults.

## Left to the builder

- Choosing the specific 24 Commons images to fill the matrix (show the user a
  contact sheet before committing them).
- Exact pixel-comparison format from `djxl` (PPM vs PFM for any non-8-bit output).
- Parallelism details of the encode step.

## Branch and merge order (decided by the user)

This work builds on `main` (branch `t3/explain-test-coverage`) and **merges
before** `chore/bump-deps-issue-2`, so the benchmark can measure the dependency
bump: run `bench/perf.py run` on `main` with this work, then on the bump branch
rebased on top, then `compare`.

- Only the `deepgaze` install fix is brought over from the bump branch: `clip`
  and `einops` declared, `deepgaze-pytorch` pinned to the same commit
  (c7db17e). The PyO3 / jxl-* / Python-floor bumps stay on the bump branch.
  The bump branch will need a trivial `pyproject.toml` rebase.
- Verified: in a Python 3.13 venv with CPU torch 2.16 + torchvision 0.29 (both
  from the PyTorch CPU index), the extra installs and all 61 Python tests pass,
  including the two real-DeepGaze tests.
- **Fair comparison rule:** the before and after runs must use the *same*
  interpreter and the same installed torch/DeepGaze — i.e. a Python 3.13 venv,
  since `main` can't build on 3.15. Only rebuild the extension
  (`maturin develop`) between runs. `compare` already warns on torch-version /
  Python-version differences (add Python version to the warned fields).
- On this branch `cargo test` needs `PYO3_PYTHON=python3.13` (or
  `PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1`) because the system Python is 3.15;
  the README Testing section says so until the bump lands.
