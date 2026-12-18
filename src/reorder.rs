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
//! # Already-permuted input (Task 8)
//!
//! `SectionTable::sizes` is always in **natural** order (`headers::parse`
//! already de-permutes it). But when the *input* codestream's own TOC was
//! permuted (`SectionTable::permutation = Some(p_in)`, `p_in[nat]` =
//! physical slot holding natural section `nat`'s bytes -- see `headers.rs`),
//! the section *blobs* are laid out in the file in that physical order, not
//! natural order, so we can't locate a natural section's input bytes with a
//! plain prefix sum over `sizes` the way natural input allows.
//!
//! To locate natural section `nat`'s input bytes in general: its physical
//! slot is `p_in[nat]`; the physical-order size list is
//! `sizes_physical_in[phys] = sizes[inv_p_in[phys]]` (where `inv_p_in` is
//! `p_in`'s inverse, physical->natural); prefix-summing
//! `sizes_physical_in` gives each physical slot's byte offset. Natural
//! input is the special case `p_in = identity` (so `inv_p_in = identity`
//! and `sizes_physical_in = sizes`), which collapses to the old plain
//! prefix sum. `build_natural_lookup` below implements the general form.
//!
//! The *output* layout (`physical_to_natural` / `P` below) is entirely
//! independent of the input's permutation -- we always write a fresh TOC
//! describing our own new physical order.

use crate::headers::{self, Unsupported};
use crate::toc::{self, BitReader, BitWriter};

/// Rebuild `codestream` with its HF `GroupPass` sections physically
/// reordered so that, within each pass, group `hf_group_order[i]` becomes
/// the `i`-th HF section on disk. `hf_group_order` must be a permutation of
/// `0..num_groups`. An order that reproduces the input's current section
/// layout (the identity, for a file without a TOC permutation) returns the
/// input codestream unchanged.
pub fn reorder_codestream(
    codestream: &[u8],
    hf_group_order: &[u32],
) -> Result<Vec<u8>, Unsupported> {
    let st = headers::parse(codestream)?;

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

    // I1 (final-review fix wave): `write_permutation` (skip = 0, so its `m`
    // is exactly `num_sections`) panics past `toc::max_encodable_sections()`
    // sections -- fail gracefully here, before ever attempting the write,
    // rather than letting that panic happen and get silently swallowed by
    // the PyO3-boundary `catch_unwind` as a no-op pass-through while
    // `num_hf_groups` (see `src/lib.rs`) still claimed the frame was
    // reorderable. `num_hf_groups` applies this exact same bound so the two
    // functions never disagree.
    check_sections_encodable(num_sections)?;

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

    // Nothing moves: the requested layout is the input's own. Return the
    // input as is (the caller then returns the original file untouched)
    // rather than re-encoding an equivalent TOC.
    let input_physical_to_natural: Vec<usize> = match &st.permutation {
        Some(p_in) => {
            let mut inv = vec![usize::MAX; num_sections];
            for (nat, &phys) in p_in.iter().enumerate() {
                if let Some(slot) = inv.get_mut(phys as usize) {
                    *slot = nat;
                }
            }
            inv
        }
        None => (0..num_sections).collect(),
    };
    if physical_to_natural == input_physical_to_natural {
        return Ok(codestream.to_vec());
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

    // natural_index -> (offset, len) of that section's blob bytes in the
    // *input* codestream, handling both natural-order and already-permuted
    // input (see module doc).
    let nat_lookup = build_natural_lookup(&st, codestream)?;

    for &nat in &physical_to_natural {
        let (start, len) = nat_lookup[nat];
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

/// Builds a `natural_index -> (byte_offset, byte_len)` lookup for each
/// section's blob bytes in `codestream`, working for both a natural-order
/// input (`st.permutation == None`) and an already-permuted input
/// (`st.permutation == Some(p_in)`) -- see the module doc for the math.
fn build_natural_lookup(
    st: &headers::SectionTable,
    codestream: &[u8],
) -> Result<Vec<(usize, usize)>, Unsupported> {
    let num_sections = st.num_sections;

    // p_in[nat] = physical slot holding natural section `nat`'s bytes in
    // the input. Natural input is the identity permutation.
    let identity_p_in: Vec<u32>;
    let p_in: &[u32] = match &st.permutation {
        Some(p) => p,
        None => {
            identity_p_in = (0..num_sections as u32).collect();
            &identity_p_in
        }
    };
    if p_in.len() != num_sections {
        return Err(Unsupported::ParseError(
            "internal error: input permutation length mismatch".to_string(),
        ));
    }

    // inv_p_in[phys] = nat: p_in's inverse (physical -> natural).
    let mut inv_p_in = vec![u32::MAX; num_sections];
    for (nat, &phys) in p_in.iter().enumerate() {
        let phys = phys as usize;
        if phys >= num_sections || inv_p_in[phys] != u32::MAX {
            return Err(Unsupported::ParseError(
                "internal error: input permutation is not a valid permutation".to_string(),
            ));
        }
        inv_p_in[phys] = nat as u32;
    }

    // sizes_physical_in[phys] = the input codestream's raw (physical-order)
    // section-size list -- i.e. what headers::parse read directly off the
    // wire before de-permuting it into `st.sizes`.
    let sizes_physical_in: Vec<u64> = (0..num_sections)
        .map(|phys| st.sizes[inv_p_in[phys] as usize])
        .collect();

    // Prefix-sum to get each physical slot's byte offset in `codestream`.
    let mut phys_offsets = Vec::with_capacity(num_sections);
    let mut acc = st.sections_byte_start;
    for &sz in &sizes_physical_in {
        phys_offsets.push(acc);
        acc = acc
            .checked_add(sz as usize)
            .ok_or_else(|| Unsupported::ParseError("section size overflow".to_string()))?;
    }
    if acc != codestream.len() {
        return Err(Unsupported::ParseError(
            "section sizes do not account for the whole codestream".to_string(),
        ));
    }

    Ok((0..num_sections)
        .map(|nat| {
            let phys = p_in[nat] as usize;
            (phys_offsets[phys], st.sizes[nat] as usize)
        })
        .collect())
}

/// `Err(Unsupported::TooManySections)` if `num_sections` exceeds what
/// `toc::write_permutation` can encode (`toc::sections_encodable`, see its
/// doc comment for the `l <= 10` derivation) -- otherwise `Ok(())`.
/// Extracted as a standalone, directly-unit-testable check (see the `tests`
/// module below) so I1's boundary behavior doesn't require constructing a
/// real >1023-section codestream, which would need an image with well over
/// a thousand 256px HF groups to be a committable test fixture.
fn check_sections_encodable(num_sections: usize) -> Result<(), Unsupported> {
    if toc::sections_encodable(num_sections) {
        Ok(())
    } else {
        Err(Unsupported::TooManySections { num_sections })
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    /// I1 (final-review fix wave): `check_sections_encodable` must accept
    /// exactly `toc::max_encodable_sections()` and reject one past it with
    /// `Unsupported::TooManySections`, matching `toc::sections_encodable`'s
    /// own boundary test (`src/toc.rs::sections_encodable_boundary`) --
    /// this is the guard `reorder_codestream` calls before ever attempting
    /// `toc::write_permutation`, so the two must agree exactly.
    #[test]
    fn check_sections_encodable_boundary() {
        let max = toc::max_encodable_sections();
        assert!(check_sections_encodable(max).is_ok());

        match check_sections_encodable(max + 1) {
            Err(Unsupported::TooManySections { num_sections }) => {
                assert_eq!(num_sections, max + 1);
            }
            other => panic!("expected Err(TooManySections), got {other:?}"),
        }
    }
}
