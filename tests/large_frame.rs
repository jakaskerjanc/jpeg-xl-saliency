#![cfg(feature = "testutil")]
//! A frame with more than 1023 TOC sections (the old limit of the TOC
//! permutation encoder) must reorder losslessly. Encoding such a frame
//! needs a ~25 MP image, too big to commit, so it is made at test time
//! with `cjxl` (skipped when `cjxl` is not on PATH).

use std::process::Command;

use jxl_saliency_reorder::container::{from_codestream, to_codestream};
use jxl_saliency_reorder::headers::parse;
use jxl_saliency_reorder::reorder::reorder_codestream;
use jxl_saliency_reorder::testutil::{decode_rgba, decode_rgba_jxlrs};

/// 6144x4096 progressive (3 passes): 24x16 = 384 groups, 6 DC groups,
/// 2 + 6 + 384 * 3 = 1160 sections.
fn large_progressive_jxl() -> Option<Vec<u8>> {
    if Command::new("cjxl").arg("--version").output().is_err() {
        eprintln!("skipping: cjxl not found");
        return None;
    }
    let (w, h) = (6144usize, 4096usize);
    let dir = std::env::temp_dir().join(format!("jxl_large_frame_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let ppm = dir.join("large.ppm");
    let jxl = dir.join("large.jxl");
    let mut img = format!("P6\n{w} {h}\n255\n").into_bytes();
    img.reserve(w * h * 3);
    for y in 0..h {
        for x in 0..w {
            img.extend_from_slice(&[(x / 24) as u8, (y / 16) as u8, ((x ^ y) & 0xFF) as u8]);
        }
    }
    std::fs::write(&ppm, img).unwrap();
    let status = Command::new("cjxl")
        .args([ppm.to_str().unwrap(), jxl.to_str().unwrap()])
        .args(["-d", "3", "-e", "1", "-p", "--quiet"])
        .status()
        .unwrap();
    assert!(status.success(), "cjxl failed");
    let data = std::fs::read(&jxl).unwrap();
    std::fs::remove_dir_all(&dir).ok();
    Some(data)
}

#[test]
fn frame_over_1023_sections_reorders_losslessly() {
    let Some(file) = large_progressive_jxl() else { return };
    let (cs, w) = to_codestream(&file);
    let st = parse(&cs).unwrap();
    assert!(st.num_sections > 1023, "only {} sections", st.num_sections);

    let order: Vec<u32> = (0..st.num_groups as u32).rev().collect();
    let out_cs = reorder_codestream(&cs, &order).expect("large frame must be reorderable");
    let out = from_codestream(&out_cs, &w);
    assert!(out != file);
    assert!(decode_rgba(&file) == decode_rgba(&out), "jxl-oxide pixels differ");
    assert!(decode_rgba_jxlrs(&file) == decode_rgba_jxlrs(&out), "jxl-rs pixels differ");
}
