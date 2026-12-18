#![cfg(feature = "testutil")]
//! Issue #3: a successful reorder must keep every non-codestream container
//! box (Exif, XMP, JUMBF, `jbrd`, `jxll`, unknown boxes) in its original
//! order, and replace only the codestream box(es).

use jxl_saliency_reorder::container::{from_codestream, to_codestream};
use jxl_saliency_reorder::headers::parse;
use jxl_saliency_reorder::reorder::reorder_codestream;
use jxl_saliency_reorder::testutil::{decode_rgba, load_fixture};

/// Independent ISOBMFF box walker (test oracle, deliberately not the
/// production parser): `(type, payload)` for each top-level box.
fn boxes(file: &[u8]) -> Vec<([u8; 4], Vec<u8>)> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while i + 8 <= file.len() {
        let size = u32::from_be_bytes(file[i..i + 4].try_into().unwrap()) as usize;
        let ty: [u8; 4] = file[i + 4..i + 8].try_into().unwrap();
        let (start, end) = match size {
            0 => (i + 8, file.len()),
            1 => {
                let ls = u64::from_be_bytes(file[i + 8..i + 16].try_into().unwrap()) as usize;
                (i + 16, i + ls)
            }
            n => (i + 8, i + n),
        };
        out.push((ty, file[start..end].to_vec()));
        i = end;
    }
    out
}

fn is_codestream(ty: &[u8; 4]) -> bool {
    ty == b"jxlc" || ty == b"jxlp"
}

fn make_box(ty: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    let mut b = ((8 + payload.len()) as u32).to_be_bytes().to_vec();
    b.extend_from_slice(ty);
    b.extend_from_slice(payload);
    b
}

fn reversed_order(cs: &[u8]) -> Vec<u32> {
    let n = parse(cs).unwrap().num_groups as u32;
    (0..n).rev().collect()
}

fn reorder_file(file: &[u8], order: &[u32]) -> Vec<u8> {
    let (cs, w) = to_codestream(file);
    let out_cs = reorder_codestream(&cs, order).unwrap();
    from_codestream(&out_cs, &w)
}

/// The lossless-JPEG fixture carries `jxlp, jbrd, brob(Exif), brob(XMP),
/// jxlp`. After reordering, the box sequence must be unchanged, the four
/// non-codestream boxes byte-for-byte, and the pixels identical.
///
/// The `jxlp` split itself must survive, not be merged into one `jxlc`:
/// libjxl only reconstructs the JPEG when `jbrd` comes before the
/// codestream frames, which is why cjxl puts the image header in the first
/// `jxlp` and the frames in the last one.
#[test]
fn reorder_keeps_metadata_boxes_in_order() {
    let file = load_fixture("metadata_jpeg.jxl");
    let (cs, _) = to_codestream(&file);
    let out = reorder_file(&file, &reversed_order(&cs));

    let before = boxes(&file);
    let after = boxes(&out);
    let types = |bs: &[([u8; 4], Vec<u8>)]| bs.iter().map(|(t, _)| *t).collect::<Vec<_>>();
    assert_eq!(types(&before), types(&after), "box sequence changed");
    let meta = |bs: &[([u8; 4], Vec<u8>)]| -> Vec<([u8; 4], Vec<u8>)> {
        bs.iter().filter(|(t, _)| !is_codestream(t)).cloned().collect()
    };
    assert_eq!(meta(&before), meta(&after), "metadata boxes changed");
    assert!(meta(&before).iter().any(|(t, _)| t == b"jbrd"), "fixture must carry jbrd");
    // The header part (before jbrd) is untouched by a reorder.
    assert_eq!(before[2], after[2], "first jxlp (image header) changed");

    assert_eq!(decode_rgba(&file), decode_rgba(&out));
}

/// A codestream shorter than the original `jxlp` split still round-trips:
/// earlier parts are clamped and the last part takes the remainder.
#[test]
fn jxlp_split_survives_a_shorter_codestream() {
    let file = load_fixture("metadata_jpeg.jxl");
    let (cs, w) = to_codestream(&file);
    let short = &cs[..cs.len() / 3];
    let (back, _) = to_codestream(&from_codestream(short, &w));
    assert_eq!(back, short);
}

/// A `jxll` (codestream level) box is required for level-10 codestreams; it
/// used to be dropped on rewrite.
#[test]
fn reorder_keeps_level_box() {
    let file = load_fixture("multigroup_container.jxl");
    // Insert a jxll box (level 10) right after ftyp: signature box (12) +
    // ftyp box (20).
    let mut with_level = file[..32].to_vec();
    with_level.extend(make_box(b"jxll", &[10]));
    with_level.extend_from_slice(&file[32..]);

    let (cs, _) = to_codestream(&with_level);
    let out = reorder_file(&with_level, &reversed_order(&cs));
    let types: Vec<[u8; 4]> = boxes(&out).iter().map(|(t, _)| *t).collect();
    assert_eq!(&types[..3], &[*b"JXL ", *b"ftyp", *b"jxll"]);
    assert_eq!(boxes(&out)[2].1, vec![10u8]);
}

/// `jxlp` parts are joined by their counter, not by file position.
#[test]
fn jxlp_parts_are_joined_in_counter_order() {
    let file = load_fixture("multigroup_bare.jxl"); // bare codestream
    let (part0, part1) = file.split_at(file.len() / 2);
    let jxlp = |counter: u32, last: bool, data: &[u8]| {
        let mut p = (counter | if last { 0x8000_0000 } else { 0 }).to_be_bytes().to_vec();
        p.extend_from_slice(data);
        make_box(b"jxlp", &p)
    };
    let sig = &load_fixture("multigroup_container.jxl")[..32]; // signature + ftyp
    let mut swapped = sig.to_vec();
    swapped.extend(jxlp(1, true, part1));
    swapped.extend(jxlp(0, false, part0));

    let (cs, _) = to_codestream(&swapped);
    assert_eq!(cs, file, "jxlp parts must be ordered by counter");
}

/// A container with both `jxlc` and `jxlp` is invalid; it must not be
/// reordered (the caller's catch_unwind turns the panic into pass-through).
#[test]
#[should_panic(expected = "jxlc and jxlp")]
fn mixed_jxlc_and_jxlp_is_rejected() {
    let file = load_fixture("multigroup_bare.jxl");
    let sig = &load_fixture("multigroup_container.jxl")[..32];
    let mut mixed = sig.to_vec();
    mixed.extend(make_box(b"jxlc", &file));
    let mut p = 0x8000_0000u32.to_be_bytes().to_vec();
    p.extend_from_slice(&file);
    mixed.extend(make_box(b"jxlp", &p));
    to_codestream(&mixed);
}
