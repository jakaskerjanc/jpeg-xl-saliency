# JXL Saliency Reorder — Design Spec

**Date:** 2026-08-29
**Status:** Approved design, pending implementation plan

## Summary

A tool that takes an already-encoded JPEG XL image and **losslessly reorders
its progressive reveal** so that the most visually salient regions sharpen
first during progressive loading. A modern saliency model (DeepGaze IIE)
predicts where human attention goes; the tool then rewrites the frame's Table
of Contents (TOC) permutation so the high-frequency (HF) groups covering
salient regions are placed first in the bitstream. **No pixel data is
re-encoded** — the decoded image is bit-identical to the input; only the order
regions appear during progressive loading changes.

Deliverable: a pip-installable Python package (`jxl_saliency`) exposing a CLI
and an importable API, with a compiled Rust extension doing the codestream
rewrite.

## Motivation

Google's `attention-center` (2021) predicts a single *attention center point*
and passes it to `cjxl --group_order=1 --center_x --center_y`, which encodes
groups in concentric squares around that point. Two limitations motivate this
project:

1. **It re-encodes.** Applying it to an existing `.jxl` means decode +
   re-encode, incurring generation loss on lossy sources.
2. **It only supports a center point.** libjxl's arbitrary saliency-map group
   ordering was removed from the API; `cjxl` only exposes center-first.

Key insight (confirmed against the JPEG XL format spec): **group order is
purely a permutation in the frame TOC.** The coded coefficients are identical
regardless of order — only their sequence in the bitstream changes. Therefore
reordering groups by saliency is a **lossless, container-level byte transform**,
and because we write the permutation ourselves we are *not* limited to the
center-first heuristic — we can order groups directly by a full saliency map.

The field has also advanced: DeepGaze IIE (robust, calibrated, clean PyTorch
API) replaces the tiny 2021 TFLite center model. SUM (WACV 2025) is the current
SOTA and a future drop-in via the swappable model interface.

## Background: relevant JPEG XL structure

- A frame is tiled into **256×256 groups**. An N-group image has N groups.
- **LF groups** (DC/LF) decode to a full 1:8 blurry preview of the *entire*
  image. Because this preview always loads first, reordering HF groups never
  leaves visual "holes."
- **HF groups** carry the detail that sharpens each group; there may be
  multiple **passes** (progressive refinement steps) per group.
- The frame's sections, in natural order:
  `[LfGlobal] [DcGroup*] [HfGlobal] [HF pass0 group0..N] [HF pass1 group0..N] ...`
- Section count: `1` if `num_groups == 1 && num_passes == 1` (single section,
  nothing to reorder); otherwise `2 + num_dc_groups + num_groups * num_passes`.
- The **TOC** after the frame header lists section byte-lengths and carries an
  **optional permutation** mapping each section's logical identity (which group)
  to its physical position in the file. The decoder uses it to reassemble
  correctly regardless of physical order.
- The permutation is stored as a **Lehmer code**, entropy-coded with JXL's ANS
  coder, inside the **bit-packed** frame-header/TOC region. Section blobs after
  the TOC are **byte-aligned**.

Progressive experience is driven purely by physical byte order. To make salient
regions sharpen first: physically move their HF section blobs earlier AND write
a permutation recording the new logical→physical mapping.

## Architecture

Three cleanly separable, independently testable units:

```
in.jxl ──► [1] pixel extractor ──► RGB array
                                      │
                                      ▼
                              [2] saliency engine ──► ranked group indices
                                      │
in.jxl (bytes) ───────────────────────┼──────────────► [3] codestream reorderer ──► out.jxl
```

The critical boundary: the **saliency side (Python/ML)** and the **bytes side
(Rust)** communicate only through a plain `list[int]` ranking of group indices.
Neither touches the other's internals.

### 1. Pixel extractor (Python)

- `load_rgb(path) -> (np.ndarray, width, height)`.
- `.jxl` → decode via libjxl/`djxl` to RGB (only to feed the model; never
  re-encoded). `.jpg`/`.png` → Pillow.
- Keeps original dimensions for group mapping; downscaling to the model's input
  size happens inside the saliency engine.

### 2. Saliency engine (Python)

- `SaliencyModel` protocol so the model is swappable (DeepGaze IIE now;
  SUM/TFLite later) without touching the reorderer.
- `predict_saliency(rgb) -> heatmap` — DeepGaze IIE (PyTorch). Weights fetched
  and cached on first run. CPU works; GPU auto-used if present.
- `rank_groups(heatmap, width, height, group_size=256) -> list[int]` — average
  saliency over each 256×256 group; return group indices sorted by descending
  mean saliency. This ranking is the entire contract handed to the reorderer.

### 3. Codestream reorderer (Rust, via PyO3) — the crux

Pure `(bytes, ranking) -> bytes`; no ML, no pixels. Internal pipeline:

- **[a] container demux** — bare codestream, or ISOBMFF boxes (`jxlc`, or split
  `jxlp`). Concatenate to one codestream.
- **[b] parse headers** — Signature → SizeHeader → ImageMetadata → FrameHeader.
  Derive `num_groups`, `num_passes`, `num_dc_groups`, and the exact section list.
- **[c] parse TOC** — read section byte-lengths + existing permutation (if any);
  compute each section's `[offset, len)`.
- **[d] classify sections** — `{LfGlobal, DcGroup*, HfGlobal}` = "preview"
  (kept physically first); `{HF pass×group}` = "reorderable".
- **[e] apply ranking** — new physical order: preview sections first, then HF
  sections ordered **pass-major**: within each pass, groups sorted by descending
  saliency (coarse detail everywhere salient-first, then finer passes).
- **[f] rewrite TOC** — emit the new permutation (Lehmer → ANS) and reordered
  lengths into the bit-packed header region; byte-align. **This is the single
  novel, correctness-critical piece.**
- **[g] reassemble** — unchanged prefix + new TOC + section blobs copied
  verbatim in the new order → re-mux into container → out.jxl.

**Implementation basis:** build on `jxl-oxide`'s `jxl-bitstream` / `jxl-frame`
crates for the (error-prone) reading half — container, frame header, TOC, and
permutation *decoding* already exist there. We add the permutation *encoder*
mirroring their decoder, validated in-process by encode→decode→assert-equal. If
the crates don't publicly expose raw section offsets, vendor the small parsing
subset needed.

### CLI + orchestrator (Python)

- `jxl-saliency IN OUT [flags]`, wiring `load_rgb → predict_saliency →
  rank_groups → rust_reorder → write OUT`.
- Flags: `--reorderable-check` (short-circuit with a clear message if the file
  is single-group/non-progressive), `--device cpu|cuda`, `--model deepgaze2e`
  (future `sum`), `--dump-map path.png`, `--verbose`.
- **No-op guard (POC finding #1):** the progressive benefit is largest when
  salient groups sit *late* in natural scan order, and negligible when saliency
  is ~uniform or already near the scan start. Compute a cheap *expected-benefit*
  score (mean natural-order rank of the top-k salient groups); if below a
  threshold, skip the rewrite and copy the input through unchanged, logging
  "no meaningful reorder benefit." Avoids churning files for no gain.
- Importable API mirrors the CLI: `reorder_by_saliency(in_path, out_path,
  model=...)`.

## Error handling

Fail loud and specific; **never silently corrupt**. The lossless invariant is
sacred.

- Non-reorderable input (single group / non-progressive) → clear message,
  non-zero exit; `--dump-map` still works.
- Unsupported frame feature encountered during parse → **abort and copy input
  through unchanged** rather than emit a possibly-broken file.
- Missing `djxl` / torch / weights → actionable install messages.
- `--reencode` fallback (decode → re-encode center-first for non-progressive
  inputs) is explicitly **out of scope for v1**.

## Testing strategy

The design isolates the risky part so it is testable without ML.

- **Reorderer (Rust) — property-based:**
  1. *Identity:* natural-order reorder decodes identically to input.
  2. *Permutation round-trip:* encode a random permutation, decode with
     `jxl-oxide` → equal. Validates the novel encoder in isolation.
  3. *Lossless invariant (acceptance test):* for any ranking,
     `decode(reorder(f)) == decode(f)` pixel-for-pixel, over a corpus of real
     `.jxl` files (varied sizes; 1 vs many groups; single vs multi-pass;
     container vs bare; with/without alpha/ICC).
  4. *Order effect:* truncating the reordered file at N% yields a sharper
     salient region than the original truncated at N%.
- **Saliency engine (Python):** heatmap shape/range checks; `rank_groups` unit
  tests on synthetic maps (a hot 256×256 block ranks first). Model output not
  asserted numerically (swappable dependency).
- **End-to-end CLI:** golden test on a committed sample `.jxl` → output decodes
  identically and has a different TOC order.
- **Benefit metric (POC finding #1):** measure *bytes-until-salient-region-
  sharp*, not a single fixed cutoff — the POC showed center-first and scanline
  converge once the natural sweep reaches the subject (equal by ~55%, but 27 vs 6
  detail at 30%). Report the byte-prefix at which the salient region's edge-detail
  reaches, say, 90% of its final value, reordered vs original.
- **Decoder pinning (POC finding #2):** partial-decode assertions must use
  tolerant decoders. `jxl-oxide` (Rust, and `jxl-oxide-wasm` for any browser)
  renders truncated input; the one-shot libjxl WASM (`@jsquash/jxl`) **throws** on
  it. CLI partial decode needs **libjxl ≥ 0.12** (`djxl --allow_partial_files`);
  0.5–0.7 cannot. Pin these in test fixtures/CI.

## Packaging

- `maturin`-built wheel: pure-Python package `jxl_saliency` + compiled Rust
  extension `jxl_saliency._reorder`.
- Torch/DeepGaze are extras (`pip install jxl-saliency[deepgaze]`) so the
  reorderer is usable standalone without the ML stack.
- CI builds per-platform wheels.

## Milestones (walking skeleton first)

1. **Rust reorderer skeleton** — parse container/frame/TOC, reorder with a
   hardcoded order (e.g. reverse), rewrite permutation, prove the lossless
   invariant on real files. *If this passes, the project is essentially proven.*
   (This is the de-risking spike, folded in as the first build step.)
2. PyO3 binding: `(bytes, ranking) -> bytes`.
3. Saliency engine + `rank_groups`.
4. CLI orchestration + prechecks + golden e2e test.
5. Polish: multi-pass ordering, container edge cases, docs.

## Findings from the concept POC (2026-08-29)

A throwaway POC (`.poc/`) encoded a real photo (leopard on a road, 2048²) two
ways with `cjxl --group_order` and compared progressive loading (native `<img>`
in flagged Chrome, and `jxl-oxide-wasm` progressive decode in any browser). It
validated the *payoff* and the *test harness*, not the TOC-rewrite crux. Findings
folded into this spec:

1. **Benefit is position/byte-window dependent** → benefit metric + no-op guard
   (above). 30% prefix: salient region detail 27 (reordered) vs 6 (scanline);
   equal by ~55% once the natural sweep reaches the subject.
2. **Decoder tooling is picky** → decoder pinning (above): `jxl-oxide` for partial
   decode; libjxl ≥ 0.12 for `--allow_partial_files`.
3. **Default output is the ISOBMFF container**, not a bare codestream (cjxl prints
   "including container"). The reorderer's container demux/re-mux step [a]/[g] is
   mandatory, and tests must cover container *and* bare inputs.
4. **The stock cjxl center path is buggy/limited** — it fails when `-p` is combined
   with explicit `--center_x/--center_y` (cjxl 0.12), and only takes a single
   center point. This *reinforces* building our own TOC rewrite: direct control of
   a full saliency ranking, bypassing cjxl. Note single-pass VarDCT already
   reorders HF groups usefully, so multi-pass input is a bonus, not a requirement.
5. **Native browser JXL is limited today (Aug 2026)** — see Non-goals/limitations.

## Development environment

Reproducible dev/test needs (Ubuntu 24.04 reference):

- **Python 3** + `pip`/`venv`, **PyTorch** + **DeepGaze IIE** (ML side).
- **Rust** via `rustup` + **`maturin`** (reorderer + PyO3 wheel).
- **libjxl ≥ 0.12** `cjxl`/`djxl` for building progressive test fixtures and
  partial-decode assertions — distro packages (Ubuntu 0.7) are too old; use the
  official static build or compile. `jxl-oxide` (cargo) covers Rust-side decode.
- Optional: `pillow-jxl-plugin` so the Python pixel-extractor can decode `.jxl`
  without shelling out to `djxl`.

Recommend a container/devcontainer pinning these so CI and local match.

## Non-goals (v1) / limitations

- Re-encoding non-progressive inputs to make them reorderable.
- Salient *object segmentation* (this project does fixation/attention
  prediction, not object masks).
- Modifying the encoder / contributing group-order back to libjxl.
- GUI; batch orchestration beyond a simple CLI.
- **Native browser reach is currently narrow (POC finding #5):** JXL returned to
  Chrome 145+ (Feb 2026) but is behind `chrome://flags/#enable-jxl-image-format`
  (jxl-rs decoder), not default-on until ~2H 2026; Safari ships it, Firefox is
  nightly-flagged. So the progressive-saliency payoff reaches flag-enabled/Safari
  users now, broadening through 2026. This is a deployment/roadmap caveat, not a
  correctness issue — the tool emits standard `.jxl` either way.

## Key decisions (resolved during brainstorming)

| Decision | Choice | Rationale |
|---|---|---|
| Encoding approach | Lossless TOC-permutation rewrite | No generation loss; enables full-map ordering; format-supported. |
| Ordering strategy | Strict saliency ranking of HF groups | LF preview covers the whole image, so salient-first sharpening is clean. |
| Saliency model | DeepGaze IIE | Robust, calibrated, clean PyTorch API; swappable to SUM later. |
| Form factor | Python package + CLI | Matches PyTorch/ML side; flexible. |
| Reorderer toolchain | Rust core via PyO3 on jxl-oxide | Reuses correct parsing; we hand-write only the permutation encoder. |
