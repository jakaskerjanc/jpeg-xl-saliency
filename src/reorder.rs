//! Rebuild a JXL codestream with HF (`GroupPass`) sections physically
//! reordered per a caller-supplied group order, writing a matching TOC
//! permutation.
//!
//! # Permutation direction (see `headers.rs` doc comment, Task 4)
//!
//! `SectionTable::permutation[natural_idx]` (and the TOC's `permutation`
//! field the real decoder reads) gives the **physical** slot holding the
//! data for **natural** section `natural_idx`
//! (`sizes_out[idx] = sizes[permutation[idx]]` in `jxl_frame::data::
//! Toc::parse`). So to reorder we:
//!
//! 1. Decide the new physical layout as `physical_to_natural: Vec<usize>`
//!    (physical slot -> which natural section's data lives there): the
//!    `prefix = 2 + num_dc_groups` non-HF sections (`LfGlobal`, the
//!    `LfGroup`s, `HfGlobal`) stay first and in place -- this is a hard
//!    constraint so the low-frequency preview still loads first -- then for
//!    each pass, the HF `GroupPass` sections are listed in
//!    `hf_group_order`.
//! 2. Invert that to get `P: Vec<u32>` with `P[natural] = physical`, which
//!    is exactly the array `write_permutation` (and the real decoder) wants.
//! 3. Splice: copy the codestream's bits verbatim up to `toc_bit_offset`
//!    (this reproduces the signature, image header, any leading internal
//!    frames, and the target frame header byte-for-byte), then write a
//!    fresh TOC (`permuted = 1`, `P`, then sizes in the new physical
//!    order), zero-pad to a byte boundary, then append section blobs in
//!    that same new physical order, each copied verbatim from the original
//!    file using `SectionTable::sizes` (natural order) and, since the input
//!    is natural-order, a prefix-sum over those sizes for each blob's
//!    original byte offset.
//!
//! # Scope (Task 7)
//!
//! Only **natural-order inputs** (`SectionTable::permutation == None`) are
//! handled. An already-permuted input is rejected with
//! `Unsupported::ParseError` -- Task 8 adds support for that plus the
//! arbitrary-order round-trip property test that would actually catch a
//! flipped permutation direction (identity is self-inverse, so it can't).

use crate::headers::{self, Unsupported};
use crate::toc::{self, BitReader, BitWriter};

/// Rebuild `codestream` with its HF `GroupPass` sections physically
/// reordered so that, within each pass, group `hf_group_order[i]` becomes
/// the `i`-th HF section on disk. `hf_group_order` must be a permutation of
/// `0..num_groups`. Passing the identity order (`0..num_groups`) yields a
/// codestream that decodes identically to the input.
pub fn reorder_codestream(
    codestream: &[u8],
    hf_group_order: &[u32],
) -> Result<Vec<u8>, Unsupported> {
    let st = headers::parse(codestream)?;

    // Already-permuted-input handling is deferred to Task 8 (see module
    // doc): the caller's `hf_group_order` describes a physical order over
    // natural HF-section indices, and this implementation's blob-offset
    // math assumes the *input* codestream's blobs sit at natural-order
    // offsets (a simple prefix sum over `st.sizes`), which only holds when
    // `st.permutation` is `None`.
    if st.permutation.is_some() {
        return Err(Unsupported::ParseError(
            "reorder_codestream: already-permuted input codestreams are not yet supported \
             (deferred to Task 8)"
                .to_string(),
        ));
    }

    if hf_group_order.len() != st.num_groups {
        return Err(Unsupported::ParseError(format!(
            "hf_group_order length {} != num_groups {}",
            hf_group_order.len(),
            st.num_groups
        )));
    }
    {
        let mut seen = hf_group_order.to_vec();
        seen.sort_unstable();
        let expected: Vec<u32> = (0..st.num_groups as u32).collect();
        if seen != expected {
            return Err(Unsupported::ParseError(
                "hf_group_order is not a permutation of 0..num_groups".to_string(),
            ));
        }
    }

    let prefix = 2 + st.num_dc_groups; // LfGlobal + LfGroup*num_dc_groups + HfGlobal
    let num_sections = st.num_sections;
    debug_assert_eq!(num_sections, prefix + st.num_groups * st.num_passes);

    // physical_to_natural[phys] = natural section index whose data will live
    // at physical slot `phys` in the rebuilt file.
    let mut physical_to_natural: Vec<usize> = Vec::with_capacity(num_sections);
    physical_to_natural.extend(0..prefix);
    for p in 0..st.num_passes {
        for &g in hf_group_order {
            physical_to_natural.push(prefix + p * st.num_groups + g as usize);
        }
    }
    if physical_to_natural.len() != num_sections {
        return Err(Unsupported::ParseError(
            "internal error: physical_to_natural length mismatch".to_string(),
        ));
    }
    // physical_to_natural must itself be a permutation of 0..num_sections
    // (guaranteed by construction given the checks above, but verify
    // defensively since an inversion over a non-permutation would silently
    // corrupt the TOC).
    {
        let mut check = physical_to_natural.clone();
        check.sort_unstable();
        if check != (0..num_sections).collect::<Vec<_>>() {
            return Err(Unsupported::ParseError(
                "internal error: physical_to_natural is not a valid permutation".to_string(),
            ));
        }
    }

    // P[natural] = physical: the inverse mapping, in the natural->physical
    // convention `write_permutation`/the real decoder expect (see module
    // doc).
    let mut p_nat_to_phys = vec![0u32; num_sections];
    for (phys, &nat) in physical_to_natural.iter().enumerate() {
        p_nat_to_phys[nat] = phys as u32;
    }

    // --- Reassemble ---

    let mut w = BitWriter::new();
    copy_bits_verbatim(codestream, st.toc_bit_offset, &mut w)?;

    w.write_bits(1, 1); // permuted_toc flag
    toc::write_permutation(&mut w, &p_nat_to_phys, 0);
    // `headers::parse` (mirroring `jxl_frame::data::Toc::parse`) zero-pads
    // right after the permutation section -- before the size list -- and
    // again after the size list. Missing this first pad was Task 7's first
    // bug: our own re-parse of the rebuilt stream failed at "pre-size-list
    // padding" because the size list started mid-byte.
    w.zero_pad_to_byte();
    for &nat in &physical_to_natural {
        toc::write_u32_toc(&mut w, st.sizes[nat]);
    }
    w.zero_pad_to_byte();

    let mut out = w.finish();

    // Natural-order byte offsets of each section's blob in the *original*
    // (natural-order, since `st.permutation.is_none()`) codestream, via a
    // prefix sum over `st.sizes`.
    let mut nat_offsets = Vec::with_capacity(num_sections);
    let mut acc = st.sections_byte_start;
    for &sz in &st.sizes {
        nat_offsets.push(acc);
        acc = acc
            .checked_add(sz as usize)
            .ok_or_else(|| Unsupported::ParseError("section size overflow".to_string()))?;
    }
    if acc != codestream.len() {
        return Err(Unsupported::ParseError(
            "section sizes do not account for the whole codestream".to_string(),
        ));
    }

    for &nat in &physical_to_natural {
        let start = nat_offsets[nat];
        let len = st.sizes[nat] as usize;
        let end = start
            .checked_add(len)
            .ok_or_else(|| Unsupported::ParseError("section blob overflow".to_string()))?;
        let blob = codestream
            .get(start..end)
            .ok_or_else(|| Unsupported::ParseError("section blob out of bounds".to_string()))?;
        out.extend_from_slice(blob);
    }

    Ok(out)
}

/// Copies the first `n_bits` bits of `codestream` verbatim into `w`, using
/// [`BitReader`] (LSB-first, matching [`BitWriter`]'s convention exactly --
/// see `toc.rs`'s module doc) so the resulting byte content is bit-for-bit
/// identical to the source prefix.
fn copy_bits_verbatim(
    codestream: &[u8],
    n_bits: usize,
    w: &mut BitWriter,
) -> Result<(), Unsupported> {
    let mut r = BitReader::new(codestream);
    let mut remaining = n_bits;
    while remaining > 0 {
        let chunk = remaining.min(32);
        let v = r
            .read_bits(chunk)
            .map_err(|e| Unsupported::ParseError(format!("bit-splice prefix copy: {e}")))?;
        w.write_bits(v, chunk);
        remaining -= chunk;
    }
    Ok(())
}
