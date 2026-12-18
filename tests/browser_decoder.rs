#![cfg(feature = "testutil")]
//! jxl-rs (the `jxl` crate) is the JPEG XL decoder in Chrome and Firefox,
//! i.e. where progressive loading of a reordered file actually happens. Our
//! TOC encoder uses a valid but rarely used single-symbol prefix code that
//! jxltran's parser rejects, so check that jxl-rs reads it.

use jxl_saliency_reorder::container::{from_codestream, to_codestream};
use jxl_saliency_reorder::headers::parse;
use jxl_saliency_reorder::reorder::reorder_codestream;
use jxl_saliency_reorder::testutil::{decode_rgba_jxlrs, load_fixture};

fn shuffled(n: usize, seed: u64) -> Vec<u32> {
    let mut v: Vec<u32> = (0..n as u32).collect();
    let mut s = seed;
    for i in (1..n).rev() {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let j = (s >> 33) as usize % (i + 1);
        v.swap(i, j);
    }
    v
}

#[test]
fn jxlrs_decodes_reordered_files_identically() {
    for name in [
        "multigroup_container.jxl",
        "multigroup_bare.jxl",
        "multigroup_permuted.jxl",
        "metadata_jpeg.jxl",
    ] {
        let file = load_fixture(name);
        let reference = decode_rgba_jxlrs(&file);
        let (cs, w) = to_codestream(&file);
        let n = parse(&cs).unwrap().num_groups;
        for seed in 0..3u64 {
            let out_cs = reorder_codestream(&cs, &shuffled(n, seed)).unwrap();
            let out = from_codestream(&out_cs, &w);
            assert!(
                reference == decode_rgba_jxlrs(&out),
                "jxl-rs pixels differ: {name} seed {seed}"
            );
        }
    }
}
