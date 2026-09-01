#![cfg(feature = "testutil")]

use jxl_saliency_reorder::container::{from_codestream, to_codestream};
use jxl_saliency_reorder::headers::{parse, Unsupported};
use jxl_saliency_reorder::reorder::reorder_codestream;
use jxl_saliency_reorder::testutil::{decode_rgba, load_fixture};

#[test]
fn oracle_decodes_multigroup_fixture() {
    let data = load_fixture("multigroup_container.jxl");
    let (w, h, px) = decode_rgba(&data);
    assert!(w >= 512 && h >= 512);
    assert_eq!(px.len(), (w * h * 4) as usize);
}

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

/// Regression test for fix round 1: a codestream with more than one
/// *displayed* frame (an animation) must be rejected as
/// `Unsupported::MultiFrame`, not silently accepted with a `SectionTable`
/// built from only the last frame. `animation.jxl` is a genuine 2-frame
/// APNG-sourced animation (64x64, duration 100ms/frame), converted with
/// `cjxl`; `jxlinfo` confirms two distinct "Frame:" entries with nonzero
/// duration, i.e. two displayed keyframes with the first having
/// `is_last == false`.
#[test]
fn animation_is_rejected_as_multi_frame() {
    let (cs, _) = to_codestream(&load_fixture("animation.jxl"));
    match parse(&cs) {
        Err(Unsupported::MultiFrame) => {}
        other => panic!("expected Unsupported::MultiFrame, got {other:?}"),
    }
}

/// Task 6, Step 6: `multigroup_permuted.jxl` already contains a
/// libjxl-written, entropy-coded TOC permutation. Task 4's `headers::parse`
/// fully decodes it (via the real `jxl_coding::Decoder` +
/// `jxl_coding::read_permutation`, reused unmodified) into
/// `SectionTable::permutation`; this just confirms that decode succeeds and
/// yields a genuine permutation of `0..num_sections`, i.e. that the
/// production read path (independent of `write_permutation` above) is
/// exercised against a real libjxl-encoded bitstream.
#[test]
fn reads_libjxl_written_permutation() {
    let (cs, _) = to_codestream(&load_fixture("multigroup_permuted.jxl"));
    let st = parse(&cs).expect("parse");
    let perm = st
        .permutation
        .expect("permuted fixture must carry a permutation");
    assert_eq!(perm.len(), st.num_sections);
    // sanity: it's a valid permutation
    let mut seen = perm.clone();
    seen.sort();
    assert_eq!(seen, (0..st.num_sections as u32).collect::<Vec<_>>());
}

/// Task 7: reassembling with the identity HF group order must decode
/// pixel-identically to the original file. This does not by itself prove
/// the natural->physical permutation direction is correct (identity is
/// self-inverse) -- Task 8's arbitrary-order property test covers that.
#[test]
fn identity_order_is_pixel_identical() {
    for name in ["multigroup_container.jxl", "multigroup_bare.jxl"] {
        let (cs, w) = to_codestream(&load_fixture(name));
        let st = parse(&cs).unwrap();
        let identity: Vec<u32> = (0..st.num_groups as u32).collect();
        let out_cs = reorder_codestream(&cs, &identity).unwrap();
        let out = jxl_saliency_reorder::container::from_codestream(&out_cs, w);
        assert_eq!(
            decode_rgba(&load_fixture(name)),
            decode_rgba(&out),
            "{name}"
        );
    }
}
