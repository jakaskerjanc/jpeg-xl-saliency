# Test Corpus, Perf Benchmark, CLI Folder Mode — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Commit a 24-photo real-world corpus, prove reorder is pixel-lossless on all of it across six encode modes, add a CLI folder mode, and add a folder-style perf benchmark (real DeepGaze + fake model) with a `compare` command.

**Architecture:** Per-stage timing is added to `reorder_by_saliency`; a new `batch.py` (`reorder_files` / `reorder_folder`) is the single folder code path used by both the CLI and the benchmark. A test-side helper (`python/tests/corpus_util.py`) owns the manifest, encode modes, encode cache and decode; the opt-in `corpus` pytest and `bench/perf.py` both import it.

**Tech Stack:** Python 3.13 venv, numpy, Pillow, pytest; libjxl 0.13 `cjxl`/`djxl` CLIs; torch 2.16 CPU + deepgaze-pytorch (extra); Wikimedia Commons API (fetch script only).

**Spec:** `docs/superpowers/specs/2026-12-18-test-corpus-and-perf-bench-design.md`

## Global Constraints

- Dev env: Python **3.13** venv at `.venv` (gitignored). Setup: `uv venv -p 3.13 .venv && VIRTUAL_ENV=.venv uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu && VIRTUAL_ENV=.venv uv pip install maturin pytest -e '.[deepgaze]'`. Do **not** bump PyO3/jxl crates or `requires-python` on this branch.
- Rust tests on this branch: `PYO3_PYTHON=python3.13 cargo test --features testutil`.
- Encoder effort `-e 7` everywhere; never `-e 9`. Corpus inputs are JPEGs, so every non-`jpeg_recompress` mode passes `--lossless_jpeg=0`.
- Plan call (deviation from spec §5 wording): per-file stage timings are carried on `FileResult.stages` instead of a separate `timings` list argument to `reorder_files`.
- Corpus: ≥ 20 images (target 24), total ≈ 50 MB; licenses CC0 / Public domain / CC BY (any version); CC BY-SA only if a slot can't be filled otherwise; 8-bit RGB or grayscale JPEG, no CMYK, ≥ 1 grayscale.
- Default `pytest` run must stay fast: corpus e2e is `@pytest.mark.corpus`, deselected by default.
- Generated data is gitignored: `tests/corpus/.cache/`, `bench/results/`.
- Fetch script User-Agent is generic (`jxl-saliency-corpus-fetch/1.0`); no personal details.
- Single-file CLI behaviour and exit codes are unchanged.
- Bench defaults: passes 3 (deepgaze) / 10 (fake), `min_benefit=0.0`, corpus encoded in `lossy` mode.
- `compare` flags a change only if |Δmedian| > max(IQR_A, IQR_B) **and** > 5 %; always exits 0.

## Review Focus

- **JPEG with EXIF orientation ≠ 1.** `cjxl` stores orientation; `load_rgb` decodes oriented pixels, so the heatmap may be transposed relative to the coded group grid (`ceil(w/256)*ceil(h/256)` is swap-symmetric, so no error is raised). Expected: either aligned, or the bug is surfaced. → Task 4 includes one oriented image; Task 5 test `test_oriented_image_dims_match_codestream`. **If it fails, stop and report to the user — do not fix in this branch.**
- **Interrupted encode leaves a half-written cache file**, later treated as valid. Expected: cache writes are atomic. → Task 5 test `test_encode_cache_is_atomic`.
- **Folder with non-ASCII / spaced filenames and upper-case `.JXL`.** Expected: processed, same name in output. → Task 2 test `test_unicode_and_uppercase_names`.
- **Output dir nested inside input dir** (`photos/out`). Expected: allowed; the listing is taken before writing, so outputs aren't reprocessed. → Task 2 test `test_output_dir_inside_input_dir`.
- **Output path exists as a regular file in folder mode.** Expected: usage error exit 2, nothing written. → Task 3 test `test_folder_output_is_existing_file`.

---

### Task 1: Per-stage timings in `reorder_by_saliency`

**Files:**
- Modify: `python/jxl_saliency/orchestrator.py` (`reorder_by_saliency`)
- Test: `python/tests/test_orchestrator.py`

**Interfaces:**
- Produces: `reorder_by_saliency(..., timings: dict[str, float] | None = None)`. When a dict is passed it is filled with `time.perf_counter()` durations in seconds under keys from `STAGES = ("read", "num_groups", "decode_pixels", "predict", "rank", "benefit", "reorder", "write")` (module constant). Stages not reached (early return) are absent. `write` covers both the reorder write and the no-benefit copy.

- [ ] **Step 1: Write failing tests** in `test_orchestrator.py`:
  - `test_timings_recorded_for_reorder`: multigroup fixture, `HotCornerModel`, `min_benefit=0.0`, `timings={}` → `set(timings) == set(STAGES)`, all values `>= 0`.
  - `test_timings_early_return`: `single_group.jxl` → `set(timings) == {"read", "num_groups"}`.
  - `test_timings_default_none_unchanged`: call without `timings` → still `Status.REORDERED`.
- [ ] **Step 2:** `pytest python/tests/test_orchestrator.py -v` → new tests FAIL (unexpected kwarg).
- [ ] **Step 3: Implement.** Wrap each stage with a small context manager `_stage(timings, name)` that is a no-op when `timings is None`.
- [ ] **Step 4:** `pytest python/tests -q` → all pass.
- [ ] **Step 5: Commit** `feat: optional per-stage timings in reorder_by_saliency`.

---

### Task 2: Batch library — `reorder_files` / `reorder_folder`

**Files:**
- Create: `python/jxl_saliency/batch.py`
- Test: `python/tests/test_batch.py`

**Interfaces:**
- Consumes: Task 1 `reorder_by_saliency(..., timings=)`, `Status`, `UnsupportedGroupSize`.
- Produces:
  ```python
  @dataclass
  class FileResult:
      path: Path
      status: Status | None        # None when error is set
      error: str | None
      num_groups: int
      benefit: float
      seconds: float               # wall time for this file
      stages: dict[str, float]     # Task 1 timings for this file

  def list_jxl(in_dir: Path) -> list[Path]          # *.jxl, case-insensitive, non-recursive, sorted by name
  def reorder_files(paths: Sequence[Path], out_dir: Path, *, model: SaliencyModel,
                    dump_dir: Path | None = None, min_benefit: float = 0.15, top_k: int = 8,
                    on_result: Callable[[FileResult], None] | None = None) -> list[FileResult]
  def reorder_folder(in_dir: Path, out_dir: Path, **kw) -> list[FileResult]
  class FolderUsageError(ValueError)                 # same-dir, out_dir is a file, in_dir not a dir
  ```
  Behaviour (spec §5): output keeps each file's name in `out_dir` (created with `parents=True`); `NOT_REORDERABLE` and `NO_BENEFIT` outputs are byte-identical copies of the input; any exception from one file becomes `FileResult(error=str(e) or type(e).__name__, status=None)` and the loop continues; `dump_dir` → `dump_map=dump_dir / f"{p.stem}.png"`. `reorder_folder` raises `FolderUsageError` if `out_dir.resolve() == in_dir.resolve()` or `out_dir` exists and is not a directory; it takes the listing before creating/writing anything.

- [ ] **Step 1: Write failing tests** in `test_batch.py` (use a `HotCornerModel` with a call counter; build input folders in `tmp_path` by copying fixtures):
  - `test_mixed_folder`: folder with `a.jxl` (multigroup), `b.jxl` (single_group), `notes.txt`, `bad.jxl` (`b"\x00garbage"`), `min_benefit=0.0` → results for exactly `a,b,bad` in that order; `a` REORDERED and output differs from input; `b` and `bad` NOT_REORDERABLE (garbage reports 1 group via the pass-through invariant) with output bytes == input; `notes.txt` absent from output.
  - `test_error_continues`: monkeypatch `batch.reorder_by_saliency` to raise `UnsupportedGroupSize("boom")` for `a.jxl` only → `a` has `error == "boom"`, `status is None`, no output file for `a`; `b` still processed.
  - `test_no_benefit_copies`: `min_benefit=1.1` → NO_BENEFIT, output == input.
  - `test_same_dir_refused`: `reorder_folder(d, d)` raises `FolderUsageError`; directory contents unchanged.
  - `test_empty_folder`: returns `[]`, `out_dir` created.
  - `test_dump_dir_writes_one_png_per_image`: `dump_dir` gets `a.png` for the multigroup file.
  - `test_on_result_called_per_file` and `stages` non-empty for the reordered file.
  - `test_unicode_and_uppercase_names`: files `čaša slika.JXL` (multigroup) → processed, output has identical name.
  - `test_output_dir_inside_input_dir`: `reorder_folder(d, d / "out")` → result count == input `.jxl` count; running it a second time still yields the same count (outputs in `d/out` are not listed).
- [ ] **Step 2:** `pytest python/tests/test_batch.py -v` → FAIL (module missing).
- [ ] **Step 3: Implement** `batch.py` per Interfaces.
- [ ] **Step 4:** `pytest python/tests -q` → all pass.
- [ ] **Step 5: Commit** `feat: batch reorder_files/reorder_folder library`.

---

### Task 3: CLI folder mode

**Files:**
- Modify: `python/jxl_saliency/cli.py`
- Test: `python/tests/test_cli.py`

**Interfaces:**
- Consumes: Task 2 `reorder_folder`, `list_jxl`, `FileResult`, `FolderUsageError`.
- Produces: `cli.main(argv) -> int` with folder mode when `input` is a directory. Output lines (exact formats, `{p}` is the input path as given joined with the file name):
  - `"  {p}: reordered {n} groups (benefit {b:.2f})"`
  - `"  {p}: no benefit ({b:.2f}), copied unchanged"`
  - `"  {p}: not reorderable, copied unchanged"`
  - `"  {p}: ERROR {message}"`
  - final: `"done: {N} files — {r} reordered, {c} copied, {f} failed ({total:.1f} s, model load {load:.1f} s)"`
  - empty folder: `"no .jxl files in {in_dir}"`, exit 0.
  Exit codes: 0 ok, 1 if any file failed, 2 usage error (dir + file mix, same dir, output is an existing file, missing output). `--dump-map DIR` in folder mode is a directory. `--reorderable-check DIR`: one line per file (reuse single-file wording) + `"{k} of {N} reorderable"`; exit 0 if k ≥ 1 else 1. The model is constructed once, timed for the "model load" figure.

- [ ] **Step 1: Write failing tests** (monkeypatch `cli._make_model` to a counting fake as existing tests do):
  - `test_folder_mode_mixed`: folder with multigroup + single_group + corrupt bytes, `--min-benefit 0` → exit 0; output dir has all three `.jxl` names; `_make_model` called exactly once.
  - `test_folder_mode_error_exit_1`: monkeypatch `batch.reorder_by_saliency` to raise `UnsupportedGroupSize("boom")` for one file → exit 1, stdout has `ERROR boom`, summary shows `1 failed`.
  - `test_folder_mode_summary_line`: stdout's last line matches `r"^done: 2 files — 1 reordered, 1 copied, 0 failed \(\d+\.\d s, model load \d+\.\d s\)$"` for multigroup + single_group with `--min-benefit 0`.
  - `test_folder_same_dir_is_usage_error` → 2.
  - `test_folder_output_is_existing_file` → 2, file unchanged.
  - `test_dir_input_file_output_mix` (dir in, `x.jxl` existing file out) → 2; and file in, existing dir out → 2.
  - `test_folder_empty` → 0, prints `no .jxl files in`.
  - `test_folder_reorderable_check` → prints `1 of 2 reorderable`, exit 0; folder of only single_group → exit 1.
  - Existing single-file tests still pass unchanged.
- [ ] **Step 2:** `pytest python/tests/test_cli.py -v` → new tests FAIL.
- [ ] **Step 3: Implement** in `cli.py`; keep the single-file branch's code path and messages untouched. Update `input`/`output` help text to mention folders.
- [ ] **Step 4:** `pytest python/tests -q` → all pass.
- [ ] **Step 5: Commit** `feat: CLI folder mode (one model load per folder)`.

---

### Task 4: Corpus — selection, fetch script, manifest, images

**Files:**
- Create: `tests/corpus/selection.json`, `tests/corpus/fetch_corpus.py`, `tests/corpus/manifest.json`, `tests/corpus/README.md`, `tests/corpus/NN-<slug>.jpg` × 24
- Create: `python/tests/test_corpus_manifest.py` (runs by default; cheap)

**Interfaces:**
- Produces: `tests/corpus/manifest.json` = `{"images": [entry, ...]}`, entry keys: `file`, `width`, `height`, `bytes`, `sha256`, `source_page`, `download_url`, `author`, `license`, `license_url`, `content`, `slot`, `resized_locally` (bool), `exif_orientation` (int, 1 if none). `width`/`height` are the JPEG's **stored** dimensions (Pillow `Image.open(p).size`, no transpose).
- `selection.json` = list of `{"title": "File:...jpg", "slot": str, "target_width": int | null, "content": str, "exif_orientation": int?}`. `target_width: null` = full original.
- Slots (names used in `slot`, counts from spec §1): `tiny`×2, `strip`×2, `boundary`×3, `exact`×2, `typical`×5, `camera`×3, `tall`×2, `pano`×2, `huge`×2, `odd`×1, `heavy`×1 (≥ 15 MB file; added at user request — 25 images total).

- [ ] **Step 1: Write failing test** `test_corpus_manifest.py`:
  - `test_manifest_integrity`: every entry's file exists, sha256 and byte size match, `Image.open(...).size == (width, height)`, `format == "JPEG"`, `mode in {"RGB", "L"}`.
  - `test_manifest_coverage`: `len(images) >= 20`; per-slot counts equal the spec counts; ≥ 1 entry with mode `L`; ≥ 1 with `exif_orientation != 1`; ≥ 1 with `max(w,h) <= 256`; ≥ 1 with `w % 256 == 1 or h % 256 == 1`; ≥ 1 with `w/h >= 4.5`; ≥ 1 with `h/w >= 2.5`; ≥ 1 with `w*h >= 25e6`; ≥ 1 with both dims odd.
  - `test_licenses_allowed`: every `license` matches `^(CC0|Public domain|CC BY( \d\.\d)?|CC BY-SA \d\.\d)$`; at most 3 BY-SA entries.
  - `test_corpus_size_budget`: total bytes ≤ 60 MB.
- [ ] **Step 2:** `pytest python/tests/test_corpus_manifest.py -v` → FAIL (no manifest).
- [ ] **Step 3: Implement `fetch_corpus.py`** (stdlib `urllib` + Pillow; run with the venv python): reads `selection.json`; per entry queries `https://commons.wikimedia.org/w/api.php?action=query&prop=imageinfo&iiprop=url|size|mime|extmetadata&iiurlwidth=<W>&titles=<title>&format=json`; downloads `thumburl` if `target_width` set, else `url`; if the delivered width ≠ `target_width`, downloads the original and resizes locally (Lanczos, `quality=92`, keep aspect, `resized_locally=true`); converts CMYK → reject; for entries with `exif_orientation`, re-saves with that EXIF orientation tag (`quality="keep"`). Names output `NN-<slug>.jpg` (`NN` = 01..24 in selection order, slug = ASCII lowercase of the title, ≤ 40 chars). Writes `manifest.json` (author/license from `extmetadata` `Artist` (HTML stripped), `LicenseShortName`, `LicenseUrl`). `--verify` mode: re-downloads and reports sha256 mismatches without overwriting (exit 1 on any mismatch). Sleep 1 s between requests.
- [ ] **Step 4: Write `selection.json`.** Pick 24 Commons Featured/Quality JPEGs to fill the slots and the coverage test, varying content (people, animals, macro, landscape, night, architecture/text, aerial, texture, flat sky). Prefer CC0/PD/CC BY.
- [ ] **Step 5:** run `python tests/corpus/fetch_corpus.py` → 24 files + manifest; `pytest python/tests/test_corpus_manifest.py -v` → PASS. Adjust `selection.json` and re-run until it passes.
- [ ] **Step 6: User checkpoint.** Build a contact sheet (Pillow, 6×4 thumbnails with `NN WxH license` captions) in the scratchpad and **show it to the user; wait for approval** before committing images.
- [ ] **Step 7:** write `tests/corpus/README.md` (what it is, attribution table generated from the manifest: file, author, license, source link; how to add an image).
- [ ] **Step 8: Commit** `test: add 24-image real-world corpus with manifest and fetch script`.

---

### Task 5: Corpus helper — modes, encode cache, decode, fake model; pytest config

**Files:**
- Create: `python/tests/corpus_util.py`, `python/tests/test_corpus_util.py`
- Modify: `pyproject.toml` (pytest config), `.gitignore`

**Interfaces:**
- Consumes: Task 4 manifest.
- Produces (`corpus_util.py`):
  ```python
  CORPUS_DIR: Path; CACHE_DIR: Path        # tests/corpus, tests/corpus/.cache
  MODES: dict[str, list[str]] = {
      # Inputs are JPEGs: every mode except jpeg_recompress needs --lossless_jpeg=0,
      # otherwise cjxl refuses non-zero distance ("Must not set non-zero distance
      # in combination with --lossless_jpeg=1") or silently transcodes.
      "lossy":           ["-d", "1", "-e", "7", "--lossless_jpeg=0"],
      "lossy_bare":      ["-d", "1", "-e", "7", "--lossless_jpeg=0", "--container=0"],
      "centerfirst":     ["-d", "1", "-e", "7", "--lossless_jpeg=0", "--group_order=1"],
      "progressive":     ["-d", "1", "-e", "7", "--lossless_jpeg=0", "-p"],
      "lossless":        ["-d", "0", "-e", "3", "--lossless_jpeg=0"],
      "jpeg_recompress": [],                   # JPEG fed directly; cjxl defaults to lossless JPEG transcode
  }
  @dataclass(frozen=True) class CorpusImage: file: Path; width: int; height: int; sha256: str; slot: str; exif_orientation: int
  def load_manifest() -> list[CorpusImage]
  def tools_available() -> bool                    # cjxl and djxl on PATH
  def cjxl_version() -> str                        # first line of `cjxl --version`
  def encode(img: CorpusImage, mode: str) -> Path  # cached
  def encode_all(images, modes, workers: int | None = None) -> dict[tuple[str, str], Path]  # ThreadPoolExecutor, default os.cpu_count()
  def decode_pixels(path: Path) -> np.ndarray      # djxl → PNG in a temp dir → np.asarray(Image.open(...))
  def expected_reorderable(img: CorpusImage, mode: str) -> bool   # mode != "lossless" and max(w, h) > 256
  def expected_groups(img: CorpusImage) -> int     # ceil(w/256) * ceil(h/256)
  class GaussianFakeModel:                         # SaliencyModel; precompute() then predict() is a dict lookup
      def precompute(self, rgb_by_shape_key) -> None   # see below
      def predict(self, rgb: np.ndarray) -> np.ndarray
  ```
  Cache file: `CACHE_DIR / f"{img.sha256[:16]}-{mode}-{key}.jxl"` where `key = sha256(json([MODES[mode], cjxl_version()]))[:12]`. Writes go to `<name>.tmp-<pid>` then `os.replace` (atomic). `GaussianFakeModel.predict(rgb)` returns a float32 Gaussian centred at (0.7·W, 0.6·H) with σ = 0.2·max(W, H); it memoises by `rgb.shape` so after the first call per shape it costs a dict lookup. `bench/perf.py` warms it before timing.
- `pyproject.toml`: `[tool.pytest.ini_options]` `markers = ["corpus: real-world corpus end-to-end (slow; run with -m corpus)"]`, `addopts = "-m 'not corpus'"`, `testpaths = ["python/tests"]`.
- `.gitignore`: add `tests/corpus/.cache/`, `bench/results/`.

- [ ] **Step 1: Write failing tests** `test_corpus_util.py` (skip whole module if `not tools_available()`); use the smallest corpus image:
  - `test_encode_is_cached`: second `encode` returns same path, mtime unchanged.
  - `test_cache_key_depends_on_flags`: monkeypatch `MODES["lossy"]` to different flags → different path.
  - `test_encode_cache_is_atomic`: monkeypatch `subprocess.run` used by `encode` to write half a file then raise → no file at the final cache path afterwards.
  - `test_decode_pixels_shape`: shape == (h, w, 3) or (h, w) for grayscale (oriented-dims aware: compare as a set `{h, w}`).
  - `test_expected_reorderable_table`: tiny image + lossy → False; typical + lossless → False; typical + lossy → True.
  - `test_fake_model_memoised`: two `predict` calls on same shape return the same object.
  - `test_oriented_image_dims_match_codestream`: for the manifest entry with `exif_orientation != 1`, encode `lossy`, then `load_rgb(path)` dims vs `jxlinfo`/manifest stored dims. Assert `(w, h)` from `load_rgb` equals stored `(width, height)`. **If this fails it's a real alignment bug — stop and report (see Review Focus).**
- [ ] **Step 2:** `pytest python/tests/test_corpus_util.py -v` → FAIL.
- [ ] **Step 3: Implement** `corpus_util.py`, pytest config, `.gitignore`.
- [ ] **Step 4:** `pytest -q` → default suite passes, corpus-marked tests deselected (none exist yet); `pytest python/tests/test_corpus_util.py -v` → PASS.
- [ ] **Step 5: Commit** `test: corpus helper (encode modes, atomic cache, djxl decode, fake model)`.

---

### Task 6: End-to-end corpus test

**Files:**
- Create: `python/tests/test_corpus.py`

**Interfaces:**
- Consumes: Task 5 `corpus_util` (all), `jxl_saliency.reorder`, `num_hf_groups`, Task 1 `reorder_by_saliency`.

- [ ] **Step 1: Write the test.** Module-level `pytestmark = [pytest.mark.corpus, pytest.mark.skipif(not tools_available(), reason="needs cjxl and djxl")]`. Session fixture `encoded` = `encode_all(load_manifest(), MODES)`. Parametrize `test_roundtrip[image-mode]` over manifest × `MODES` (ids `f"{img.file.stem}-{mode}"`):
  - `data = encoded[...].read_bytes()`; `n = num_hf_groups(data)`.
  - `assert (n > 1) == expected_reorderable(img, mode)`.
  - Reorderable: `assert n == expected_groups(img)`; `ref = decode_pixels(src)`; orders = `[reversed]` + 3 shuffles (`random.Random(seed).shuffle`, seeds 0,1,2) + the order from `reorder_by_saliency(src, tmp, model=GaussianFakeModel(), min_benefit=0.0)` (use the written file directly). For each: output bytes ≠ input (skip this check if the order equals identity); `np.array_equal(decode_pixels(out), ref)` with message naming image, mode, order kind.
  - Not reorderable: `reorder(data, [0]) == data`.
- [ ] **Step 2:** `pytest -m corpus -x -q` (first run encodes; note wall time). Expected: 144 PASS. Any failure is a real finding: stop and report with the failing id, don't loosen the assertion.
- [ ] **Step 3:** re-run `pytest -m corpus -q` warm; record wall time for the README.
- [ ] **Step 4: Commit** `test: end-to-end lossless corpus test across six encode modes`.

---

### Task 7: `bench/perf.py run`

**Files:**
- Create: `bench/perf.py`
- Test: `python/tests/test_perf.py`

**Interfaces:**
- Consumes: Task 2 `reorder_files`, `FileResult`; Task 5 `load_manifest`, `encode_all`, `GaussianFakeModel`, `cjxl_version`. `perf.py` inserts `<repo>/python/tests` into `sys.path` to import `corpus_util`.
- Produces: `run(model: str, passes: int, device: str, threads: int | None, seed: int, out: Path | None, images: list[CorpusImage] | None = None) -> Path` (returns result path) and CLI `python bench/perf.py run --model {deepgaze,fake} [--passes N] [--device cpu|cuda] [--threads N] [--seed 0] [--out PATH]`. Result JSON (schema version 1):
  ```json
  {"schema": 1, "created_utc": "...",
   "env": {"git_commit": "...", "git_dirty": false, "cpu_model": "...", "cpu_count": 8,
           "python": "3.13.x", "numpy": "...", "torch": "... | null", "torch_threads": 4,
           "device": "cpu", "cjxl": "...", "power_profile": "performance | null", "on_ac": true},
   "settings": {"model": "fake", "passes": 10, "seed": 0, "corpus_mode": "lossy", "min_benefit": 0.0},
   "startup_s": 5.9,
   "passes": [{"index": 0, "wall_s": 12.3,
               "files": [{"name": "01-x.jxl", "status": "reordered", "error": null,
                          "num_groups": 64, "seconds": 0.6, "stages": {"read": 0.0001, "...": 0}}]}]}
  ```
  Behaviour: encode corpus (`lossy`) and copy encoded files into a temp input dir named after the corpus stems **before** timing; `startup_s` = time to import torch + construct DeepGaze (fake: construct + `predict` warm-up on each image's shape, reported as startup); each pass calls `reorder_files(shuffled_paths, tmp_out, model=m, min_benefit=0.0)` with `random.Random(seed + index).shuffle`; `wall_s` = wall time of that call. Default passes: 3 deepgaze / 10 fake. Default out: `bench/results/<YYYYmmddTHHMMSSZ>-<short commit>-<model>.json` (`-dirty` suffix on commit if dirty). `--threads` → `torch.set_num_threads`. Console summary: startup; pass 1 wall; median pass wall; per-stage median of per-pass sums; per-image median `seconds` with min–max.

- [ ] **Step 1: Write failing tests** `test_perf.py` (import `bench/perf.py` via `importlib.util.spec_from_file_location`):
  - `test_run_fake_smoke`: `run("fake", passes=2, ..., images=<2 smallest reorderable manifest images>, out=tmp_path/"r.json")` → file exists; `schema == 1`; `len(passes) == 2`; each pass has 2 files; reordered files' `stages` keys ⊆ `STAGES`; `env.cpu_count == os.cpu_count()`; pass file order differs between passes or across seeds (use 3 images, check at least one of passes 0/1 differs from sorted order).
  - Skip module if `not tools_available()`.
- [ ] **Step 2:** `pytest python/tests/test_perf.py -v` → FAIL.
- [ ] **Step 3: Implement** `bench/perf.py` `run` + argparse with subcommands (`compare` stub raising `SystemExit("not implemented")` until Task 8).
- [ ] **Step 4:** `pytest python/tests/test_perf.py -v` → PASS; then real smoke: `.venv/bin/python bench/perf.py run --model fake --passes 2` completes and prints the summary.
- [ ] **Step 5: Commit** `feat(bench): folder-style perf benchmark with real and fake models`.

---

### Task 8: `bench/perf.py compare`

**Files:**
- Modify: `bench/perf.py`
- Test: `python/tests/test_perf.py`

**Interfaces:**
- Produces: `compare(a: Path, b: Path) -> str` (report text; CLI prints it, exit 0). Metrics: `total` (per-pass `wall_s`) and each stage in `STAGES` (per-pass sum of that stage over files). For each metric compute over passes: median and IQR (`statistics.quantiles(n=4)`; IQR = 0 if < 2 passes). `Δ% = (medB − medA) / medA · 100`. Verdict `"slower"` / `"faster"` if `|medB − medA| > max(IQR_A, IQR_B)` and `|Δ%| > 5`, else `"~same"`. Env warning line `"WARNING: environments differ: <field> (<a> vs <b>), ..."` over fields `cpu_model, cpu_count, torch_threads, device, power_profile, on_ac, python, torch` plus `settings.model`. Table columns: `metric | A median | B median | Δ% | verdict`.

- [ ] **Step 1: Write failing tests** with synthetic result dicts written to `tmp_path`:
  - `test_compare_flags_real_slowdown`: A totals [10, 10.2, 9.9], B [12, 12.1, 11.9] → `total` row verdict `slower`.
  - `test_compare_ignores_noise`: A [10, 11, 9], B [10.3, 11.2, 9.4] → `~same`.
  - `test_compare_small_change_under_5pct`: tight IQRs, Δ = 3 % → `~same`.
  - `test_compare_warns_on_env_diff`: different `power_profile` → report contains `WARNING: environments differ: power_profile`.
  - `test_compare_single_pass`: 1 pass each, Δ = 20 % → `slower` (IQR 0).
- [ ] **Step 2:** run → FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4:** `pytest python/tests/test_perf.py -v` → PASS.
- [ ] **Step 5: Commit** `feat(bench): compare two perf results with noise-aware verdicts`.

---

### Task 9: README, full verification, baseline numbers

**Files:**
- Modify: `README.md` (new "Testing" and "Benchmarking" sections)

- [ ] **Step 1: Write README sections:** dev env setup (Global Constraints command), `pytest` (default), `pytest -m corpus` (with measured cold/warm times from Task 6), `PYO3_PYTHON=python3.13 cargo test --features testutil`, folder-mode CLI example, `bench/perf.py run --model fake|deepgaze`, `compare A B`, and the fair-comparison rule (same interpreter, same torch; rebuild only the extension between runs; plugged in, same power profile).
- [ ] **Step 2: Full verification:**
  - `PYO3_PYTHON=python3.13 cargo test --features testutil` → 18 passed.
  - `.venv/bin/python -m pytest -q` → all pass, corpus deselected.
  - `.venv/bin/python -m pytest -m corpus -q` → 144 passed.
  - `.venv/bin/python bench/perf.py run --model fake` and `--model deepgaze` → both complete; keep the two JSONs.
  - `.venv/bin/python bench/perf.py compare <fake.json> <fake.json>` → all `~same`.
  - `jxl-saliency tests/fixtures <tmp>/out` (real DeepGaze) → summary line, exit 0.
- [ ] **Step 3: Commit** `docs: testing and benchmarking guide`.
- [ ] **Step 4:** Report to the user: corpus test result, both benchmark summaries (these are the "before" baseline for the dependency bump), and the paths of the result JSONs.
