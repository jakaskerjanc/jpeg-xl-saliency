//! JXL container (ISOBMFF box) demux/remux.
//!
//! Converts an ISOBMFF-wrapped or bare `.jxl` file to its raw codestream
//! bytes and back.

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Wrapping {
    Bare,
    Container,
}

const SIG_BARE: [u8; 2] = [0xFF, 0x0A];
const SIG_BOX: [u8; 12] = [0, 0, 0, 0x0C, b'J', b'X', b'L', b' ', 0x0D, 0x0A, 0x87, 0x0A];
/// ISO/IEC 18181-2 mandates an `ftyp` box as the second box of a JXL container.
/// size 20, major brand `jxl `, minor version 0, compatible brand `jxl `.
const FTYP_BOX: [u8; 20] = [
    0, 0, 0, 0x14, b'f', b't', b'y', b'p', b'j', b'x', b'l', b' ', 0, 0, 0, 0, b'j', b'x', b'l',
    b' ',
];

pub fn to_codestream(file: &[u8]) -> (Vec<u8>, Wrapping) {
    if file.len() >= 2 && file[0..2] == SIG_BARE {
        return (file.to_vec(), Wrapping::Bare);
    }
    assert!(file.len() >= 12 && file[0..12] == SIG_BOX, "not a JXL file");
    let mut cs = Vec::new();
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
            (i + 16, i + ls)
        } else if size == 0 {
            (i + 8, file.len()) // box extends to EOF
        } else {
            (i + 8, i + size)
        };
        // Adversarial box sizes (e.g. a largesize of 0, giving box_end == i)
        // would stall or run past the buffer; require forward progress and
        // in-bounds end. A hang here is uncatchable by the caller's
        // catch_unwind, so this guard is the DoS backstop.
        if box_end <= i || box_end > file.len() {
            break;
        }
        match kind {
            b"jxlc" => cs.extend_from_slice(&file[payload_start..box_end]),
            b"jxlp" => cs.extend_from_slice(&file[payload_start + 4..box_end]), // skip seq no.
            _ => {}
        }
        i = box_end;
    }
    (cs, Wrapping::Container)
}

pub fn from_codestream(codestream: &[u8], w: Wrapping) -> Vec<u8> {
    match w {
        Wrapping::Bare => codestream.to_vec(),
        Wrapping::Container => {
            let mut out = Vec::new();
            out.extend_from_slice(&SIG_BOX);
            out.extend_from_slice(&FTYP_BOX);
            // single jxlc box: [size:4][type:4]["jxlc"][payload]
            let boxlen = (8 + codestream.len()) as u32;
            out.extend_from_slice(&boxlen.to_be_bytes());
            out.extend_from_slice(b"jxlc");
            out.extend_from_slice(codestream);
            out
        }
    }
}
