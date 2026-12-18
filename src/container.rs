//! JXL container (ISOBMFF box) demux/remux.
//!
//! Converts an ISOBMFF-wrapped or bare `.jxl` file to its raw codestream
//! bytes and back. For a container, every box that is not part of the
//! codestream (Exif, XMP, JUMBF, `jbrd`, `jxll`, `jxli`, unknown boxes) is
//! kept byte-for-byte, in its original order, and the codestream box layout
//! is kept too: a `jxlc` stays one `jxlc`, and `jxlp` parts keep their
//! positions, counters and byte lengths (the last part, by counter, takes
//! whatever the new codestream adds or removes).
//!
//! Keeping the `jxlp` split matters, not just the boxes: libjxl only
//! reconstructs a JPEG when `jbrd` precedes the codestream frames, so cjxl
//! writes `jxlp(header), jbrd, ..., jxlp(frames)`. Merging the parts into
//! one `jxlc` would put the frames before `jbrd`. A reorder only changes
//! bytes from the last frame's TOC onward, so the header part stays
//! identical.
//!
//! Keeping `jbrd` is valid after a reorder: it stores how to rebuild the
//! original JPEG from the decoded DCT coefficients, and reordering only
//! moves whole sections, so the coefficients do not change. Keeping `jxli`
//! (frame index) is valid too: it holds frame start offsets, and a reorder
//! only rewrites bytes from the last frame's TOC onward.

#[derive(Clone, Debug, PartialEq)]
pub enum Wrapping {
    Bare,
    Container(Layout),
}

/// The boxes of a container file, with the codestream box(es) collapsed to
/// one placeholder.
#[derive(Clone, Debug, PartialEq)]
pub struct Layout {
    parts: Vec<Part>,
}

#[derive(Clone, Debug, PartialEq)]
enum Part {
    /// A non-codestream box: header and payload, verbatim.
    Verbatim(Vec<u8>),
    /// The `jxlc` box: the whole codestream.
    Jxlc,
    /// A `jxlp` box: its counter word (with the last-part flag) and its
    /// original payload length, excluding the counter.
    Jxlp { word: u32, len: usize },
}

const SIG_BARE: [u8; 2] = [0xFF, 0x0A];
const SIG_BOX: [u8; 12] = [0, 0, 0, 0x0C, b'J', b'X', b'L', b' ', 0x0D, 0x0A, 0x87, 0x0A];

/// Splits `file` into its raw codestream and the wrapping needed to rebuild
/// it. Panics on input that is not a JXL file or whose container is invalid
/// (`jxlc` mixed with `jxlp`, duplicate `jxlp` counters); callers catch the
/// panic and pass the input through unchanged.
pub fn to_codestream(file: &[u8]) -> (Vec<u8>, Wrapping) {
    if file.len() >= 2 && file[0..2] == SIG_BARE {
        return (file.to_vec(), Wrapping::Bare);
    }
    assert!(file.len() >= 12 && file[0..12] == SIG_BOX, "not a JXL file");
    let mut parts = Vec::new();
    let mut jxlc: Vec<u8> = Vec::new();
    let mut has_jxlc = false;
    let mut jxlp: Vec<(u32, &[u8])> = Vec::new();
    let mut i = 0usize;
    while i + 8 <= file.len() {
        let size = u32::from_be_bytes(file[i..i + 4].try_into().unwrap()) as usize;
        let kind = &file[i + 4..i + 8];
        let (payload_start, box_end) = if size == 1 {
            // 64-bit largesize
            if i + 16 > file.len() {
                break; // truncated before the largesize field
            }
            let ls = u64::from_be_bytes(file[i + 8..i + 16].try_into().unwrap()) as usize;
            (i + 16, i.saturating_add(ls))
        } else if size == 0 {
            (i + 8, file.len()) // box extends to EOF
        } else {
            (i + 8, i + size)
        };
        // Adversarial box sizes (e.g. a largesize of 0, giving box_end == i)
        // would stall or run past the buffer; require forward progress and
        // in-bounds end. A hang here is uncatchable by the caller's
        // catch_unwind, so this guard is the DoS backstop.
        if box_end <= i || box_end > file.len() || payload_start > box_end {
            break;
        }
        match kind {
            b"jxlc" => {
                assert!(!has_jxlc, "more than one jxlc box");
                has_jxlc = true;
                parts.push(Part::Jxlc);
                jxlc.extend_from_slice(&file[payload_start..box_end]);
            }
            b"jxlp" => {
                assert!(box_end - payload_start >= 4, "jxlp box too small");
                let word = u32::from_be_bytes(file[payload_start..payload_start + 4].try_into().unwrap());
                let data = &file[payload_start + 4..box_end];
                parts.push(Part::Jxlp { word, len: data.len() });
                jxlp.push((word & 0x7FFF_FFFF, data));
            }
            _ => parts.push(Part::Verbatim(file[i..box_end].to_vec())),
        }
        i = box_end;
    }
    assert!(!(has_jxlc && !jxlp.is_empty()), "container mixes jxlc and jxlp boxes");
    let cs = if has_jxlc {
        jxlc
    } else {
        jxlp.sort_by_key(|&(counter, _)| counter);
        assert!(
            jxlp.windows(2).all(|w| w[0].0 != w[1].0),
            "duplicate jxlp counter"
        );
        jxlp.iter().flat_map(|&(_, data)| data.iter().copied()).collect()
    };
    (cs, Wrapping::Container(Layout { parts }))
}

pub fn from_codestream(codestream: &[u8], w: &Wrapping) -> Vec<u8> {
    match w {
        Wrapping::Bare => codestream.to_vec(),
        Wrapping::Container(layout) => {
            let ranges = jxlp_ranges(&layout.parts, codestream.len());
            let mut ranges = ranges.into_iter();
            let mut out = Vec::with_capacity(codestream.len() + 1024);
            for part in &layout.parts {
                match part {
                    Part::Verbatim(bytes) => out.extend_from_slice(bytes),
                    Part::Jxlc => write_box(&mut out, b"jxlc", &[], codestream),
                    Part::Jxlp { word, .. } => {
                        let (start, end) = ranges.next().expect("one range per jxlp part");
                        write_box(&mut out, b"jxlp", &word.to_be_bytes(), &codestream[start..end]);
                    }
                }
            }
            out
        }
    }
}

/// The codestream byte range each `jxlp` part gets, in file order. Parts are
/// filled in counter order with their original lengths (clamped to what is
/// left), and the last part by counter takes the remainder.
fn jxlp_ranges(parts: &[Part], total: usize) -> Vec<(usize, usize)> {
    let jxlp: Vec<(u32, usize)> = parts
        .iter()
        .filter_map(|p| match p {
            Part::Jxlp { word, len } => Some((word & 0x7FFF_FFFF, *len)),
            _ => None,
        })
        .collect();
    let mut by_counter: Vec<usize> = (0..jxlp.len()).collect();
    by_counter.sort_by_key(|&i| jxlp[i].0);
    let mut ranges = vec![(0, 0); jxlp.len()];
    let mut pos = 0usize;
    for (k, &i) in by_counter.iter().enumerate() {
        let end = if k + 1 == by_counter.len() { total } else { (pos + jxlp[i].1).min(total) };
        ranges[i] = (pos, end);
        pos = end;
    }
    ranges
}

/// Writes one box; `prefix` goes before `payload` (the `jxlp` counter).
fn write_box(out: &mut Vec<u8>, kind: &[u8; 4], prefix: &[u8], payload: &[u8]) {
    let body = (prefix.len() + payload.len()) as u64;
    match u32::try_from(8 + body) {
        Ok(size) => {
            out.extend_from_slice(&size.to_be_bytes());
            out.extend_from_slice(kind);
        }
        Err(_) => {
            // Too big for a 32-bit size: size field 1, then a 64-bit largesize.
            out.extend_from_slice(&1u32.to_be_bytes());
            out.extend_from_slice(kind);
            out.extend_from_slice(&(16 + body).to_be_bytes());
        }
    }
    out.extend_from_slice(prefix);
    out.extend_from_slice(payload);
}
