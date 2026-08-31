#![cfg(feature = "testutil")]

use jxl_saliency_reorder::container::{from_codestream, to_codestream};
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
