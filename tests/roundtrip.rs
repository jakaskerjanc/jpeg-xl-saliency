#![cfg(feature = "testutil")]

use jxl_saliency_reorder::container::{from_codestream, to_codestream};
use jxl_saliency_reorder::headers::{parse, Unsupported};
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
