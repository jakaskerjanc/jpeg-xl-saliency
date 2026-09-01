//! Minimal LSB-first bit reader plus the JXL "TOC" `U32` codec.
//!
//! This is a small, independent bit-level primitive — deliberately *not*
//! built on `jxl_bitstream::Bitstream` — because Task 5 adds `write_u32_toc`
//! (a writer) to this same file, and `jxl-bitstream` is decode-only. Having
//! our own minimal reader here means the reader/writer pair the encoder
//! needs live together and can be round-trip tested against each other,
//! without requiring a write-side extension to a third-party crate.
//!
//! Bit order matches the JPEG XL bitstream convention (verified against
//! `jxl_bitstream::Bitstream`'s implementation, see `src/headers.rs`):
//! bits are consumed LSB-first within each byte, then the next byte, i.e.
//! bit `i` (0-indexed from the start of the buffer) is
//! `(bytes[i / 8] >> (i % 8)) & 1`.
//!
//! `headers::parse` positions this reader at an exact bit offset (computed
//! via `jxl_bitstream::Bitstream::num_read_bits()`) by skipping that many
//! bits from the start of the same underlying codestream buffer, so the two
//! readers stay bit-for-bit in sync despite being separate implementations.

/// Errors from [`BitReader`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    /// Ran out of bits before the requested read/skip could complete.
    UnexpectedEof,
    /// `zero_pad_to_byte` found a non-zero padding bit.
    NonZeroPadding,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnexpectedEof => write!(f, "unexpected end of bitstream"),
            Self::NonZeroPadding => write!(f, "zero_pad_to_byte read a non-zero bit"),
        }
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

/// LSB-first bit reader over a borrowed byte slice.
pub struct BitReader<'a> {
    bytes: &'a [u8],
    bit_pos: usize,
}

impl<'a> BitReader<'a> {
    pub fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, bit_pos: 0 }
    }

    /// Absolute bit position (from the start of `bytes`) of the next bit to
    /// be read.
    pub fn bit_pos(&self) -> usize {
        self.bit_pos
    }

    fn read_bit(&mut self) -> Result<u32> {
        let byte_idx = self.bit_pos / 8;
        let bit_idx = self.bit_pos % 8;
        let byte = *self.bytes.get(byte_idx).ok_or(Error::UnexpectedEof)?;
        self.bit_pos += 1;
        Ok(((byte >> bit_idx) & 1) as u32)
    }

    /// Reads and consumes `n` bits (`n <= 32`), LSB of the value read first.
    pub fn read_bits(&mut self, n: usize) -> Result<u32> {
        debug_assert!(n <= 32);
        let mut v: u32 = 0;
        for i in 0..n {
            v |= self.read_bit()? << i;
        }
        Ok(v)
    }

    /// Skips `n` bits without interpreting them.
    pub fn skip_bits(&mut self, n: usize) -> Result<()> {
        let new_pos = self.bit_pos.checked_add(n).ok_or(Error::UnexpectedEof)?;
        if new_pos.div_ceil(8) > self.bytes.len() {
            return Err(Error::UnexpectedEof);
        }
        self.bit_pos = new_pos;
        Ok(())
    }

    /// Performs `ZeroPadToByte` as defined in the JPEG XL specification:
    /// advances to the next byte boundary, requiring the skipped bits to be
    /// zero.
    pub fn zero_pad_to_byte(&mut self) -> Result<()> {
        let byte_boundary = self.bit_pos.div_ceil(8) * 8;
        let n = byte_boundary - self.bit_pos;
        if n == 0 {
            return Ok(());
        }
        if self.read_bits(n)? != 0 {
            return Err(Error::NonZeroPadding);
        }
        Ok(())
    }
}

/// LSB-first bit writer, the exact inverse of [`BitReader`]: bit `i` written
/// (0-indexed from the start of the output) lands at
/// `(out[i / 8] >> (i % 8)) & 1`, matching the JPEG XL bitstream convention.
#[derive(Default)]
pub struct BitWriter {
    bytes: Vec<u8>,
    bit_pos: usize,
}

impl BitWriter {
    pub fn new() -> Self {
        Self::default()
    }

    fn write_bit(&mut self, bit: u32) {
        let byte_idx = self.bit_pos / 8;
        let bit_idx = self.bit_pos % 8;
        if byte_idx == self.bytes.len() {
            self.bytes.push(0);
        }
        self.bytes[byte_idx] |= ((bit & 1) as u8) << bit_idx;
        self.bit_pos += 1;
    }

    /// Writes the low `n` bits of `value` (`n <= 32`), LSB first, matching
    /// [`BitReader::read_bits`].
    pub fn write_bits(&mut self, value: u32, n: usize) {
        debug_assert!(n <= 32);
        for i in 0..n {
            self.write_bit((value >> i) & 1);
        }
    }

    /// Finishes the stream, zero-padding the final partial byte, and returns
    /// the underlying bytes.
    pub fn finish(self) -> Vec<u8> {
        self.bytes
    }
}

/// Reads one JXL TOC `U32` size entry: a 2-bit selector followed by a
/// `{10,14,22,30}`-bit payload, added to bases `{0,1024,17408,4211712}`
/// respectively (per the JPEG XL specification's `U32` coding used for TOC
/// entry sizes, and matching `jxl_frame::data::Toc::parse`'s
/// `bitstream.read_u32(U(10), 1024 + U(14), 17408 + U(22), 4211712 + U(30))`
/// call).
pub fn read_u32_toc(r: &mut BitReader) -> Result<u64> {
    const BASES: [u64; 4] = [0, 1024, 17408, 4211712];
    const WIDTHS: [usize; 4] = [10, 14, 22, 30];
    let sel = r.read_bits(2)? as usize;
    let payload = r.read_bits(WIDTHS[sel])? as u64;
    Ok(BASES[sel] + payload)
}

/// Writes one JXL TOC `U32` size entry: picks the smallest selector `s`
/// whose `[BASES[s], BASES[s] + 2^WIDTHS[s] - 1]` range covers `value`,
/// then writes the 2-bit selector followed by the `WIDTHS[s]`-bit payload
/// `value - BASES[s]`. Mirrors [`read_u32_toc`]'s bases/widths exactly.
///
/// # Panics
/// Panics if `value` exceeds the largest representable value
/// (`4211712 + 2^30 - 1`).
pub fn write_u32_toc(w: &mut BitWriter, value: u64) {
    const BASES: [u64; 4] = [0, 1024, 17408, 4211712];
    const WIDTHS: [usize; 4] = [10, 14, 22, 30];
    for sel in 0..4 {
        let max = BASES[sel] + (1u64 << WIDTHS[sel]) - 1;
        if value <= max {
            w.write_bits(sel as u32, 2);
            w.write_bits((value - BASES[sel]) as u32, WIDTHS[sel]);
            return;
        }
    }
    panic!("value {value} too large for JXL TOC U32 codec");
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn u32_toc_roundtrip() {
        for v in [
            0u64, 1, 1023, 1024, 5000, 17407, 17408, 100000, 4211711, 4211712, 9_999_999,
        ] {
            let mut w = BitWriter::new();
            write_u32_toc(&mut w, v);
            let bytes = w.finish();
            let mut r = BitReader::new(&bytes);
            assert_eq!(read_u32_toc(&mut r).unwrap(), v, "value {v}");
        }
    }
}
