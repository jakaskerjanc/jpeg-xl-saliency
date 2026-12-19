# Agent guide

## Using jxl-saliency on a folder of images

You do not need to clone or build this repository to use the tool. It is
not on PyPI: install from a GitHub release's wheels. With
[uv](https://docs.astral.sh/uv/) installed:

```bash
uvx --find-links https://github.com/jakaskerjanc/jpeg-xl-saliency/releases/expanded_assets/v0.1.0 jxl-saliency IN_FOLDER OUT_FOLDER --json
```

Use the newest tag from
https://github.com/jakaskerjanc/jpeg-xl-saliency/releases in place of
`v0.1.0` (`gh release list -R jakaskerjanc/jpeg-xl-saliency`). If there is no
release yet, build from source instead; this compiles the Rust core and needs
`cargo`:

```bash
uvx --from git+https://github.com/jakaskerjanc/jpeg-xl-saliency jxl-saliency IN_FOLDER OUT_FOLDER --json
```

No uv? `pip install --find-links <same URL> jxl-saliency` (Python 3.11–3.14),
then run `jxl-saliency`.

What to expect:

- **First run downloads about 420 MB** (the DeepGaze IIE weights, from
  DeepGaze's GitHub release) and prepares the model. Progress goes to stderr
  in lines starting `jxl-saliency:`. It can take a few minutes; do not kill it.
  Later runs reuse the cache. Set `JXL_SALIENCY_CACHE` to choose the cache
  folder.
- **Only `.jxl` files directly in IN_FOLDER are processed**: no recursion,
  other file types are ignored. For JPEGs, convert first with `cjxl` (libjxl):
  `cjxl photo.jpg photo.jxl` is lossless for JPEG input. To keep subfolders,
  run once per folder.
- **OUT_FOLDER must differ from IN_FOLDER.** Input files are never modified.
  Every input `.jxl` ends up in OUT_FOLDER under the same name: reordered, or
  copied unchanged when it cannot or need not be reordered.
- **Pixels never change.** Reordering only changes the order the file's 256px
  groups load in; decoded images are identical to the input.
- Processing takes a few seconds per image on a CPU (model load ~5 s once per
  run). Folder mode loads the model once, so run on a folder rather than file
  by file.

With `--json`, stdout carries one JSON object per file, then one summary
object, and nothing else:

```json
{"input": "in/a.jxl", "output": "out/a.jxl", "status": "reordered", "groups": 64, "benefit": 0.66, "seconds": 4.6, "error": null, "note": null}
{"summary": {"files": 1, "reordered": 1, "copied": 0, "failed": 0, "seconds": 9.8, "model_load_seconds": 5.2}}
```

| `status` | Meaning | Output file |
|---|---|---|
| `reordered` | salient groups now load first | written |
| `no_benefit` | they already loaded early (score below `--min-benefit`, default 0.15) | copied unchanged |
| `not_reorderable` | single 256px group, animation, lossless/modular, or unreadable | copied unchanged |
| `error` | something failed; see `error` | not written |

Exit status: 0 = done, 1 = at least one file failed, 2 = bad arguments.

Report to the user: how many files were reordered, copied and failed (from
the summary), and any `error` lines. `--reorderable-check IN_FOLDER --json`
reports which files can be reordered without running the model.

Other options: `--device cuda` (needs `onnxruntime-gpu` in place of
`onnxruntime`), `--min-benefit 0` (reorder whenever possible), `--dump-map DIR`
(write saliency heatmaps as PNGs). `jxl-saliency --help` lists them all.

## Working on this repository

- Setup: `uv sync` (needs a Rust toolchain; builds the extension into `.venv`).
- Tests: `.venv/bin/python -m pytest` (fast suite); `-m model` runs the real
  DeepGaze model (downloads weights once); `-m corpus` needs `cjxl`/`djxl`
  (libjxl ≥ 0.13). Rust: `PYO3_PYTHON=$PWD/.venv/bin/python cargo test --features testutil`.
- The Rust core (`src/`) is the lossless TOC reorderer; Python
  (`python/jxl_saliency/`) is decoding, saliency, ranking and the CLI.
- The DeepGaze weights must never be committed or bundled: DeepGaze has no
  license. Only the weight-free graph and layout in
  `python/jxl_saliency/models/` are shipped; `tools/export_deepgaze_onnx.py`
  regenerates them (needs `uv sync --group deepgaze-torch`).
- README.md documents behaviour, testing, benchmarking and releasing; keep it
  in step with changes.
