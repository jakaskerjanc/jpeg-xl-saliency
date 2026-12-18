//! Parse a JXL codestream far enough to locate the frame TOC and describe
//! its section byte-layout as a [`SectionTable`].
//!
//! # Investigation findings (Task 4, Step 1)
//!
//! Verified against the *installed* sources under
//! `~/.cargo/registry/src/.../{jxl-bitstream-0.6.0,jxl-frame-0.12.1,
//! jxl-image-0.12.0,jxl-color-0.10.2,jxl-coding-0.6.0}`, which are the exact
//! versions `jxl-oxide 0.11.4` already resolves in `Cargo.lock` — not the
//! approximate API sketched in the task brief.
//!
//! ## Overall codestream layout up to the TOC
//!
//! `jxl_oxide::JxlImage::try_init` (`jxl-oxide-0.11.4/src/lib.rs:342-389`)
//! shows the authoritative parse order for a codestream:
//! 1. `jxl_image::ImageHeader::parse(bitstream, ())` — signature (the
//!    2-byte *codestream* signature `0xFF 0x0A`, read as 16 bits and
//!    checked against `0xaff`; this is distinct from the container box
//!    signature, which `container::to_codestream` has already stripped by
//!    the time `codestream` reaches us), then `SizeHeader`, `ImageMetadata`.
//! 2. If `image_header.metadata.colour_encoding.want_icc()`, an embedded ICC
//!    profile follows as an **entropy-coded** byte stream, consumed via
//!    `jxl_color::icc::read_icc(&mut bitstream)` (`jxl-color-0.10.2/src/
//!    icc/decode.rs:9`). This is not optional to skip over — the ICC stream
//!    is Brotli/ANS-coded, so its end can only be found by decoding it, not
//!    by reading a byte length. `read_icc` does exactly that (uses its own
//!    `jxl_coding::Decoder` internally) and leaves the bitstream positioned
//!    right after it.
//! 3. `bitstream.zero_pad_to_byte()`.
//! 4. If `image_header.metadata.preview.is_some()`, a preview frame
//!    (`Frame::parse` + skip its TOC-declared byte size) precedes the real
//!    frame(s). None of our fixtures have a preview (`cjxl` doesn't emit one
//!    by default); we detect this case and return `Unsupported::ParseError`
//!    rather than silently mis-parsing, since implementing preview-skip
//!    would require `Frame::parse`'s full `FrameContext` (alloc tracker +
//!    thread pool) for no benefit to this task.
//! 5. `FrameHeader::parse(bitstream, &image_header)` (`jxl-frame-0.12.1/
//!    src/lib.rs:122`, called right after `bitstream.zero_pad_to_byte()` at
//!    frame start — frame headers are **not** individually byte-aligned
//!    beyond that top-of-frame padding).
//! 6. The TOC follows immediately, at whatever bit position the frame
//!    header parse ends at (no additional padding before it) — see below.
//!
//! ## (a) TOC start position
//!
//! `jxl_frame::data::Toc::parse` (`jxl-frame-0.12.1/src/data/toc.rs:181`) is
//! `impl Bundle<&FrameHeader> for Toc`, called as `Toc::parse(bitstream,
//! &header)` immediately after `FrameHeader::parse` returns, with **no**
//! intervening `zero_pad_to_byte` — so the TOC begins at exactly
//! `bitstream.num_read_bits()` right after `FrameHeader::parse` completes.
//! We record this as `toc_bit_offset`. The very first thing at that bit
//! position is the 1-bit `permutated_toc` flag (see (c)).
//!
//! ## (b) `num_sections` derivation
//!
//! From `Toc::parse` (`toc.rs:182-189`):
//! ```text
//! let num_groups = ctx.num_groups();       // FrameHeader::num_groups()
//! let num_passes = ctx.passes.num_passes;
//! let entry_count = if num_groups == 1 && num_passes == 1 {
//!     1
//! } else {
//!     1 + ctx.num_lf_groups() + 1 + num_groups * num_passes
//! };
//! ```
//! i.e. `2 + num_dc_groups + num_groups * num_passes` in the non-trivial
//! case, matching the brief's formula and the `section_table_matches_formula`
//! test exactly. `FrameHeader::num_groups()`/`num_lf_groups()` (`header.rs:
//! 277-297`) derive from `color_sample_width/height` and `group_dim()` (=
//! `128 << group_size_shift`, default shift 1 → 256) /
//! `lf_group_dim()` (= `group_dim() * 8`, default 2048) — matching the
//! brief's "group dim 256" / "DC group dim 2048" defaults. We call these
//! methods directly (`header.num_groups()`, `header.num_lf_groups()`,
//! `header.passes.num_passes`) rather than re-deriving from raw dimensions,
//! since they're the authoritative, already-tested source.
//!
//! ## (c) Permutation-presence flag and coding
//!
//! Immediately at `toc_bit_offset` (`toc.rs:195`):
//! ```text
//! let permutated_toc = bitstream.read_bool()?;   // 1 bit
//! let permutation = if permutated_toc {
//!     let mut decoder = jxl_coding::Decoder::parse(bitstream, 8)?;
//!     decoder.begin(bitstream)?;
//!     let permutation = jxl_coding::read_permutation(bitstream, &mut decoder, entry_count, 0)?;
//!     decoder.finalize()?;
//!     permutation
//! } else { Vec::new() };
//! bitstream.zero_pad_to_byte()?;
//! let sizes = (0..entry_count)
//!     .map(|_| bitstream.read_u32(U(10), 1024 + U(14), 17408 + U(22), 4211712 + U(30)))
//!     .collect::<...>()?;
//! bitstream.zero_pad_to_byte()?;
//! ```
//! So: 1-bit flag, then (if set) an entropy-coded permutation — a
//! context-modeled ANS/prefix stream (`jxl_coding::Decoder` with 8
//! distributions) decoding a Lehmer-code representation
//! (`jxl_coding::read_permutation`, `jxl-coding-0.6.0/src/permutation.rs`)
//! — then `zero_pad_to_byte`, then `entry_count` `U32`-coded sizes (2-bit
//! selector, `{10,14,22,30}`-bit payloads, bases `{0,1024,17408,4211712}` —
//! exactly the codec `toc::read_u32_toc` implements), then a final
//! `zero_pad_to_byte` before section data begins.
//!
//! **Permutation semantics** (derived from how `Toc::parse` uses the
//! decoded array, `toc.rs:242-254`): the raw `sizes` list is read in
//! **physical/bitstream order** (the order section blobs are actually laid
//! out in the file). When `permutated_toc` is set, `permutation[idx]` gives
//! the physical slot holding the data for natural/logical section index
//! `idx` (`sizes_out[idx] = sizes[permutation[idx]]` in `Toc::parse`). So to
//! produce `SectionTable::sizes` in natural order (as the brief requires),
//! we must apply this same remap: `sizes[idx] = raw_sizes[permutation[idx]
//! as usize]`. `jxl_frame::data::Toc`'s own fields (`groups`,
//! `bitstream_to_original`, `original_to_bitstream`) are private with no
//! public accessor for the natural-order size list or the permutation
//! array itself — only `iter_bitstream_order()` (physical order) and
//! `total_byte_size()` are exposed — so we cannot simply read `Toc`'s
//! output; we re-derive natural-order sizes ourselves via the remap above.
//!
//! ## Design consequence: who parses what
//!
//! We reuse `jxl-image`/`jxl-frame`'s `ImageHeader`/`FrameHeader` parsers
//! (ruling 2: prefer reusing these over hand-rolling), and reuse
//! `jxl-coding`'s entropy decoder + `read_permutation` to fully decode the
//! TOC permutation when present (this is "other jxl-oxide sub-crates" per
//! ruling 2 — reusing the entropy coder to consume/decode the permutation
//! is unavoidable: its end can only be found by decoding it, exactly like
//! the ICC profile). But we read the `permutated_toc` bit and the size list
//! ourselves via `toc::BitReader`/`toc::read_u32_toc` (ruling 1) — the
//! `jxl_bitstream::Bitstream` used for the header/permutation part is only
//! used to locate the bit offset where the size list starts
//! (`bitstream.num_read_bits()` after the post-permutation
//! `zero_pad_to_byte()`); from that exact bit offset we construct a fresh
//! `toc::BitReader` over the same `codestream` buffer and skip to it. Both
//! readers implement the same LSB-first bit convention (verified against
//! `jxl_bitstream::Bitstream`'s `refill`/`consume_bits`, see `src/toc.rs`),
//! so they stay bit-for-bit in sync.
//!
//! ## Discovered while implementing: internal (non-final) frames
//!
//! The task brief assumes the *first* `FrameHeader` in the codestream is
//! the one to build a `SectionTable` from. That's false for our own
//! `multigroup_*` fixtures: `cjxl -e 7` found repeatable texture (fur
//! spots) in the source photo and emitted a small internal patch-reference
//! frame first (`frame_type: ReferenceOnly`, observed 15x14, `encoding:
//! Modular`, `is_last: false`) *before* the real 2048x2048 `VarDCT`
//! `RegularFrame`. Naively using the first `FrameHeader` produced
//! `Unsupported::NotVarDct` for a genuinely multi-group VarDCT image —
//! confirmed by instrumenting the parse and inspecting the decoded
//! `FrameHeader` directly. Per the JXL spec/`header.rs:97-100`, `is_last`
//! defaults to `frame_type == FrameType::RegularFrame` and is only
//! explicitly coded for `is_normal_frame()` types, so `ReferenceOnly`
//! frames are always `is_last: false` — they're never the displayed final
//! frame. `parse` therefore loops: parse a frame header + its TOC (to learn
//! its total section-data byte size), and if `!header.is_last`, skip that
//! many bytes and parse the next frame header, until `is_last` is true —
//! that frame is the one `SectionTable` describes. This is unrelated to
//! `Unsupported::MultiFrame`, which instead guards trailing data *after*
//! the terminal frame's section data (checked via `sections_byte_start +
//! total_bytes == codestream.len()`).
//!
//! ## Permutation decode status
//!
//! **Fully decoded now**, not deferred: `multigroup_permuted.jxl`'s
//! permutation is read via `jxl_coding::Decoder` + `jxl_coding::
//! read_permutation` (the same calls `Toc::parse` makes internally), and
//! `SectionTable::permutation` is `Some(perm)` with `perm[idx]` = physical
//! section slot for natural index `idx`. The natural-order-only pieces
//! (`sizes`, `sections_byte_start`) are still entirely our own code per
//! ruling 1.

use jxl_bitstream::Bitstream;
use jxl_frame::header::Encoding;
use jxl_frame::FrameHeader;
use jxl_image::ImageHeader;
use jxl_oxide_common::Bundle;

use crate::toc::{self, BitReader};

/// Byte-layout of a single frame's table of contents (TOC) and sections.
///
/// `sizes` and `permutation` (when present) are indexed in **natural
/// (unpermuted) section order**: index 0 is `LfGlobal`, indices
/// `1..=num_dc_groups` are `LfGroup`s, index `num_dc_groups + 1` is
/// `HfGlobal`, and the remainder are `GroupPass`es in `(pass, group)` raster
/// order — see `jxl_frame::data::TocGroupKind`.
#[derive(Debug, Clone)]
pub struct SectionTable {
    /// Bit offset (from the start of `codestream`) where the TOC begins,
    /// i.e. the position of the 1-bit `permutated_toc` flag.
    pub toc_bit_offset: usize,
    /// Number of TOC entries / sections.
    pub num_sections: usize,
    /// Section byte sizes, in natural (unpermuted) order.
    pub sizes: Vec<u64>,
    /// If the TOC was permuted, `permutation[idx]` is the physical
    /// (bitstream) slot holding the data for natural section index `idx`.
    /// `None` for an unpermuted (natural-order) TOC.
    pub permutation: Option<Vec<u32>>,
    /// Number of 256px (default) groups (`FrameHeader::num_groups()`).
    pub num_groups: usize,
    /// Number of passes (`FrameHeader::passes.num_passes`).
    pub num_passes: usize,
    /// Number of DC (LF) groups, 2048px default
    /// (`FrameHeader::num_lf_groups()`).
    pub num_dc_groups: usize,
    /// Byte offset (from the start of `codestream`) where section blobs
    /// begin, i.e. right after the TOC's trailing zero-padding.
    pub sections_byte_start: usize,
}

/// Reasons `headers::parse` declined to produce a [`SectionTable`].
#[derive(Debug)]
pub enum Unsupported {
    /// The frame has only one section; there is nothing to reorder.
    SingleSection,
    /// The frame does not use VarDCT encoding.
    NotVarDct,
    /// The codestream contains more than one frame.
    MultiFrame,
    /// The frame has more sections than the TOC permutation encoder
    /// (`toc::write_permutation`) can represent -- see
    /// `toc::max_encodable_sections`. Added in the I1 final-review fix: very
    /// large frames now degrade gracefully to "not reorderable" instead of
    /// panicking inside the encoder.
    TooManySections { num_sections: usize },
    /// Any other parse failure (message from the underlying parser).
    ParseError(String),
}

impl std::fmt::Display for Unsupported {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::SingleSection => write!(f, "frame has a single section; nothing to reorder"),
            Self::NotVarDct => write!(f, "frame is not VarDCT-encoded"),
            Self::MultiFrame => write!(f, "codestream contains more than one frame"),
            Self::TooManySections { num_sections } => write!(
                f,
                "frame has {num_sections} sections, more than this encoder can \
                 represent (see toc::max_encodable_sections)"
            ),
            Self::ParseError(msg) => write!(f, "parse error: {msg}"),
        }
    }
}

impl std::error::Error for Unsupported {}

/// The image header's orientation field (1-8), or `None` if the header
/// can't be parsed.
pub fn orientation(codestream: &[u8]) -> Option<u32> {
    let mut bitstream = Bitstream::new(codestream);
    ImageHeader::parse(&mut bitstream, ())
        .ok()
        .map(|h| h.metadata.orientation)
}

/// Parse a raw JXL codestream (see `container::to_codestream`) far enough
/// to locate the first frame's TOC and describe its section byte-layout.
pub fn parse(codestream: &[u8]) -> Result<SectionTable, Unsupported> {
    let mut bitstream = Bitstream::new(codestream);

    let image_header = ImageHeader::parse(&mut bitstream, ())
        .map_err(|e| Unsupported::ParseError(format!("image header: {e}")))?;

    if image_header.metadata.colour_encoding.want_icc() {
        jxl_color::icc::read_icc(&mut bitstream)
            .map_err(|e| Unsupported::ParseError(format!("embedded ICC profile: {e}")))?;
    }
    bitstream
        .zero_pad_to_byte()
        .map_err(|e| Unsupported::ParseError(format!("post-image-header padding: {e}")))?;

    if image_header.metadata.preview.is_some() {
        return Err(Unsupported::ParseError(
            "preview frames are not supported".to_string(),
        ));
    }

    // A codestream can contain internal, non-displayed frames before the
    // final displayed one — e.g. libjxl's patch-reference frames
    // (`frame_type: ReferenceOnly`, `is_last: false`, `duration: 0`), which
    // our `multigroup_*` fixtures turn out to emit (a tiny e.g. 15x14
    // ReferenceOnly Modular frame precedes the real 2048x2048 VarDCT
    // frame, because `cjxl -e 7` found repeated texture to patch). Each
    // such frame still has its own well-formed header + TOC; we must walk
    // past it (using its own TOC's total byte size to skip its section
    // data) to reach the frame that matters.
    //
    // What counts as "internal/skippable" vs. "displayed" is
    // `FrameHeader::is_keyframe()` (`frame_type.is_normal_frame() &&
    // (is_last || duration != 0)`), *not* `is_last` alone: an animation's
    // non-final frame is still displayed (`duration != 0`) despite
    // `is_last == false`. Fixed after review round 1 found `!header.is_last`
    // alone would silently skip a non-final displayed animation frame and
    // build the `SectionTable` from only the last one. So: skip frames that
    // are not keyframes; the first *keyframe* we hit is either the target
    // (if `is_last`) or proof of a second displayed frame in the
    // codestream, i.e. `Unsupported::MultiFrame` (an animation) — see the
    // classification below. This is different from (and additional to) the
    // trailing-data check further down, which catches the case where a
    // well-formed single-keyframe file is somehow followed by more bytes.
    const MAX_FRAMES: usize = 64;
    for _frame_idx in 0..MAX_FRAMES {
        let header = FrameHeader::parse(&mut bitstream, &image_header)
            .map_err(|e| Unsupported::ParseError(format!("frame header: {e}")))?;

        let num_groups = header.num_groups() as usize;
        let num_dc_groups = header.num_lf_groups() as usize;
        let num_passes = header.passes.num_passes as usize;

        let num_sections = if num_groups == 1 && num_passes == 1 {
            1
        } else {
            2 + num_dc_groups + num_groups * num_passes
        };

        let toc_bit_offset = bitstream.num_read_bits();

        let permutated_toc = bitstream
            .read_bool()
            .map_err(|e| Unsupported::ParseError(format!("permutated_toc flag: {e}")))?;

        let permutation: Option<Vec<u32>> = if permutated_toc {
            let mut decoder = jxl_coding::Decoder::parse(&mut bitstream, 8)
                .map_err(|e| Unsupported::ParseError(format!("TOC permutation decoder: {e}")))?;
            decoder.begin(&mut bitstream).map_err(|e| {
                Unsupported::ParseError(format!("TOC permutation decoder begin: {e}"))
            })?;
            let perm = jxl_coding::read_permutation(
                &mut bitstream,
                &mut decoder,
                num_sections as u32,
                0,
            )
            .map_err(|e| Unsupported::ParseError(format!("TOC permutation: {e}")))?;
            decoder.finalize().map_err(|e| {
                Unsupported::ParseError(format!("TOC permutation decoder finalize: {e}"))
            })?;
            Some(perm.into_iter().map(|x| x as u32).collect())
        } else {
            None
        };

        bitstream
            .zero_pad_to_byte()
            .map_err(|e| Unsupported::ParseError(format!("pre-size-list padding: {e}")))?;

        // From here on we own the read: continue with our own bit-for-bit
        // compatible `toc::BitReader`, seeked to the exact bit offset the
        // `jxl_bitstream::Bitstream` above has reached.
        let sizes_start_bits = bitstream.num_read_bits();
        let mut r = BitReader::new(codestream);
        r.skip_bits(sizes_start_bits)
            .map_err(|e| Unsupported::ParseError(format!("seek to size list: {e}")))?;

        let mut raw_sizes = Vec::with_capacity(num_sections);
        for _ in 0..num_sections {
            let size = toc::read_u32_toc(&mut r)
                .map_err(|e| Unsupported::ParseError(format!("size list entry: {e}")))?;
            raw_sizes.push(size);
        }
        r.zero_pad_to_byte()
            .map_err(|e| Unsupported::ParseError(format!("post-size-list padding: {e}")))?;

        let sections_byte_start = r.bit_pos() / 8;
        let total_bytes: u64 = raw_sizes.iter().sum();

        // Classify the frame: `is_keyframe()` (`frame_type.is_normal_frame()
        // && (is_last || duration != 0)`) is true for a frame that is
        // actually *displayed* — as opposed to internal frames (patch
        // references, LF frames, non-displayed regular frames with
        // `duration == 0 && !is_last`) that exist only to be referenced by
        // a later frame and are never shown on their own. Using
        // `!header.is_last` alone here was a bug: a non-final *displayed*
        // keyframe (an animation frame with `is_last == false` but
        // `duration != 0`) also has `is_last == false`, so it would have
        // been silently skipped like an internal frame, and the
        // `SectionTable` would silently describe only the last animation
        // frame instead of rejecting the multi-displayed-frame file.
        if header.is_keyframe() {
            if !header.is_last {
                // A displayed keyframe that isn't the last frame means
                // this codestream has more than one displayed frame
                // (animation) — reject outright rather than silently
                // building a `SectionTable` for only the final frame.
                return Err(Unsupported::MultiFrame);
            }
            // Fall through: this is the one displayed, terminal frame.
        } else {
            // Internal (non-displayed) frame: skip past its section data
            // and parse the next frame header. Rebuild the bitstream at
            // the absolute byte offset where the next frame starts, so
            // `bitstream` (which never itself read the section-data bytes
            // — `r` did) ends up aligned to the next frame header.
            let next_frame_byte = sections_byte_start
                .checked_add(total_bytes as usize)
                .ok_or_else(|| Unsupported::ParseError("frame size overflow".to_string()))?;
            let next_frame_bits = next_frame_byte
                .checked_mul(8)
                .ok_or_else(|| Unsupported::ParseError("frame size overflow".to_string()))?;
            bitstream = Bitstream::new(codestream);
            bitstream.skip_bits(next_frame_bits).map_err(|e| {
                Unsupported::ParseError(format!("seek past internal frame: {e}"))
            })?;
            continue;
        }

        if header.encoding != Encoding::VarDct {
            return Err(Unsupported::NotVarDct);
        }
        if num_sections == 1 {
            return Err(Unsupported::SingleSection);
        }
        let end_byte = sections_byte_start
            .checked_add(total_bytes as usize)
            .ok_or_else(|| Unsupported::ParseError("frame size overflow".to_string()))?;
        if end_byte != codestream.len() {
            // Terminal frame's section data doesn't reach EOF: something
            // (more frames/animation, or trailing garbage) follows.
            return Err(Unsupported::MultiFrame);
        }

        // raw_sizes is in physical (bitstream) order; remap to natural
        // order per the permutation semantics documented above.
        let sizes: Vec<u64> = match &permutation {
            Some(perm) => perm.iter().map(|&p| raw_sizes[p as usize]).collect(),
            None => raw_sizes,
        };

        return Ok(SectionTable {
            toc_bit_offset,
            num_sections,
            sizes,
            permutation,
            num_groups,
            num_passes,
            num_dc_groups,
            sections_byte_start,
        });
    }

    Err(Unsupported::ParseError(format!(
        "no terminal frame found within {MAX_FRAMES} frames"
    )))
}
