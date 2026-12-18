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
        let rebuilt = from_codestream(&cs, &w);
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
        let out = jxl_saliency_reorder::container::from_codestream(&out_cs, &w);
        assert_eq!(
            decode_rgba(&load_fixture(name)),
            decode_rgba(&out),
            "{name}"
        );
    }
}

fn shuffled(n: usize, seed: u64) -> Vec<u32> {
    // deterministic LCG shuffle
    let mut v: Vec<u32> = (0..n as u32).collect();
    let mut s = seed;
    for i in (1..n).rev() {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let j = (s >> 33) as usize % (i + 1);
        v.swap(i, j);
    }
    v
}

/// Task 8 (acceptance test for the whole crux): reassembling with an
/// *arbitrary* HF group order -- over both natural-order and
/// already-permuted-input fixtures -- must decode pixel-identically to the
/// original. Unlike `identity_order_is_pixel_identical`, non-identity
/// orders actually exercise the natural->physical permutation direction
/// (identity is self-inverse and can't catch a flipped direction), and
/// `multigroup_permuted.jxl` exercises the already-permuted-input blob
/// lookup added in Task 8.
#[test]
fn lossless_invariant_arbitrary_orders() {
    for name in [
        "multigroup_container.jxl",
        "multigroup_bare.jxl",
        "multigroup_permuted.jxl",
    ] {
        let (cs, w) = to_codestream(&load_fixture(name));
        let st = parse(&cs).unwrap();
        let reference = decode_rgba(&load_fixture(name));
        for seed in 0..8u64 {
            let order = shuffled(st.num_groups, seed);
            let out_cs = reorder_codestream(&cs, &order).unwrap();
            let out = jxl_saliency_reorder::container::from_codestream(&out_cs, &w);
            assert_eq!(reference, decode_rgba(&out), "{name} seed {seed}");
        }
    }
}

/// Structural check that reordering actually changes the byte layout (e.g.
/// rotating the last group to the front) rather than the property test
/// above passing vacuously because `reorder_codestream` degenerated to a
/// no-op.
#[test]
fn order_effect_moves_bytes_earlier() {
    let (cs, _) = to_codestream(&load_fixture("multigroup_container.jxl"));
    let st = parse(&cs).unwrap();
    let mut order: Vec<u32> = (0..st.num_groups as u32).collect();
    order.rotate_right(1); // put the last group first
    let ident = reorder_codestream(&cs, &(0..st.num_groups as u32).collect::<Vec<_>>()).unwrap();
    let moved = reorder_codestream(&cs, &order).unwrap();
    assert_ne!(ident, moved, "reordering must change the byte layout");
}

/// Regression test for the missing-`ftyp` container bug: reordered container
/// output must be decodable by a real libjxl `djxl`, not just the tolerant
/// jxl-oxide oracle. Gated on `djxl` being locatable (env `DJXL`, PATH, or the
/// in-repo `.poc/tools/tools/djxl`).
#[test]
fn container_output_decodes_with_libjxl_djxl() {
    let djxl = std::env::var("DJXL")
        .ok()
        .filter(|p| std::path::Path::new(p).exists())
        .or_else(|| {
            let repo = concat!(env!("CARGO_MANIFEST_DIR"), "/.poc/tools/tools/djxl");
            std::path::Path::new(repo).exists().then(|| repo.to_string())
        });
    let Some(djxl) = djxl else {
        eprintln!("skipping: djxl not found (set DJXL=/path/to/djxl)");
        return;
    };
    let (cs, w) = to_codestream(&load_fixture("multigroup_container.jxl"));
    let st = parse(&cs).unwrap();
    let identity: Vec<u32> = (0..st.num_groups as u32).collect();
    let out_cs = reorder_codestream(&cs, &identity).unwrap();
    let out = from_codestream(&out_cs, &w);
    let dir = std::env::temp_dir();
    let inp = dir.join("ftyp_regression_in.jxl");
    let outp = dir.join("ftyp_regression_out.ppm");
    std::fs::write(&inp, &out).unwrap();
    let status = std::process::Command::new(&djxl)
        .arg(&inp)
        .arg(&outp)
        .output()
        .expect("run djxl");
    assert!(
        status.status.success(),
        "djxl refused reordered container output (missing ftyp box?):\n{}",
        String::from_utf8_lossy(&status.stderr)
    );
}

/// An order that reproduces the input's current section layout must return
/// the input codestream unchanged, not a re-encoded TOC. For an
/// already-permuted file that is its own (center-first) order, not the
/// identity.
#[test]
fn current_layout_order_returns_input_unchanged() {
    for name in ["multigroup_bare.jxl", "multigroup_permuted.jxl"] {
        let (cs, _) = to_codestream(&load_fixture(name));
        let st = parse(&cs).unwrap();
        let prefix = 2 + st.num_dc_groups;
        // physical slot -> natural section, then the pass-0 HF groups in
        // physical order.
        let mut phys_to_nat = vec![0usize; st.num_sections];
        match &st.permutation {
            Some(p) => p.iter().enumerate().for_each(|(nat, &ph)| phys_to_nat[ph as usize] = nat),
            None => phys_to_nat.iter_mut().enumerate().for_each(|(i, v)| *v = i),
        }
        let order: Vec<u32> = phys_to_nat[prefix..prefix + st.num_groups]
            .iter()
            .map(|&nat| (nat - prefix) as u32)
            .collect();
        let out = reorder_codestream(&cs, &order).unwrap();
        assert!(out == cs, "{name}: unchanged layout was rewritten");
    }
}

/// The self-check `reorder_codestream` runs on its own output: it accepts a
/// real reorder and rejects output whose sections do not match the input.
#[test]
fn verify_reordered_accepts_real_output_and_rejects_tampering() {
    use jxl_saliency_reorder::reorder::verify_reordered;
    let (cs, _) = to_codestream(&load_fixture("multigroup_bare.jxl"));
    let n = parse(&cs).unwrap().num_groups as u32;
    let out = reorder_codestream(&cs, &(0..n).rev().collect::<Vec<_>>()).unwrap();
    verify_reordered(&cs, &out).expect("real reorder must verify");

    // One flipped byte inside the last section's payload.
    let mut flipped = out.clone();
    let last = flipped.len() - 10;
    flipped[last] ^= 0x55;
    assert!(
        verify_reordered(&cs, &flipped).is_err(),
        "flipped byte not caught"
    );

    // A truncated codestream.
    assert!(
        verify_reordered(&cs, &out[..out.len() - 1]).is_err(),
        "truncation not caught"
    );
}
