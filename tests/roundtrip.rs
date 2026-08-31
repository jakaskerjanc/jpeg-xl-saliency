#![cfg(feature = "testutil")]

use jxl_saliency_reorder::testutil::{decode_rgba, load_fixture};

#[test]
fn oracle_decodes_multigroup_fixture() {
    let data = load_fixture("multigroup_container.jxl");
    let (w, h, px) = decode_rgba(&data);
    assert!(w >= 512 && h >= 512);
    assert_eq!(px.len(), (w * h * 4) as usize);
}
