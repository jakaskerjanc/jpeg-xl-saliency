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

    /// Absolute number of bits written so far.
    pub fn bit_len(&self) -> usize {
        self.bit_pos
    }

    /// Mirrors [`BitReader::zero_pad_to_byte`] on the write side: advances to
    /// the next byte boundary by writing zero bits (a no-op if already
    /// byte-aligned). Added for Task 7 (`reorder::reorder_codestream`),
    /// which needs the TOC's trailing `ZeroPadToByte` before section data.
    pub fn zero_pad_to_byte(&mut self) {
        let byte_boundary = self.bit_pos.div_ceil(8) * 8;
        let n = byte_boundary - self.bit_pos;
        if n > 0 {
            self.write_bits(0, n);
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

/// JXL TOC permutation codec: a pure Lehmer/factorial-number-system
/// encode/decode pair, plus a from-scratch entropy-coded bitstream writer
/// (`write_permutation`) whose output the *already-shipped, unmodified*
/// `jxl_coding::Decoder` + `jxl_coding::read_permutation` (the readers
/// `src/headers.rs` reuses, per Task 4) can decode.
///
/// # Investigation findings (Task 6, Step 1)
///
/// Verified against the *installed* `jxl-coding-0.6.0` source (the exact
/// version `jxl-oxide 0.11.4` resolves — same one `src/headers.rs` already
/// reads with), specifically `src/{lib.rs, permutation.rs, prefix.rs}`.
///
/// ## Lehmer construction (`permutation.rs`)
///
/// `read_permutation(bitstream, decoder, size, skip)` does:
/// ```text
/// end = decoder.read_varint(ctx = get_context(size))     // ctx irrelevant to us, see below
/// // require end <= size - skip
/// lehmer[0..end], each read_varint(ctx = get_context(prev_val)); prev_val
///     starts at 0, updates to the just-read value; each lehmer[i] must be
///     < size - skip - i
/// temp = (skip..size).collect()
/// permutation = (0..skip) ++ [temp.remove(lehmer[i]) for i in 0..end] ++ temp (remaining tail)
/// get_context(x) = add_log2_ceil(x).min(7)      // 8 possible contexts, 0..=7
/// ```
/// `lehmer[i]` is a *remove-from-remaining* index (an index into the
/// shrinking `temp` list, not a raw value) — `lehmer_encode`/`lehmer_decode`
/// below reproduce this exactly. `skip` leading natural sections are left
/// as the identity and excluded from Lehmer coding; our TOC use
/// (`src/headers.rs`) always calls with `skip = 0`, but `write_permutation`
/// implements the general case since it's a parameter of the interface.
///
/// ## Entropy layer: `Decoder::parse(bitstream, num_dist)` (`lib.rs`)
///
/// In order: (a) a 1-bit LZ77 enable flag — we always emit `0` (disabled);
/// (b) `DecoderInner::parse(bitstream, num_dist=8)`:
///   1. `read_clusters`: 1-bit "simple dist" flag (we emit `1`), 2-bit
///      `nbits` (we emit `0`), then 8 `nbits`-wide cluster ids — with
///      `nbits = 0` these are *zero bits total*, so all 8 contexts
///      (`get_context`'s range 0..=7) collapse onto a single cluster 0.
///      This is why the varying `ctx` argument in the pseudocode above
///      never matters to us: every context reads through the same
///      histogram/config regardless of its value.
///   2. `use_prefix_code = read_bool()`: we emit `1` (prefix/Huffman, not
///      ANS — `Coder::finalize` always succeeds for prefix streams, so
///      there's no ANS end-state to get right). `log_alphabet_size` is then
///      fixed at `15` (no bits read for it on this branch).
///   3. One `IntegerConfig::parse(bitstream, 15)` (1 cluster): 4-bit
///      `split_exponent` (`add_log2_ceil(15) == 4` bits), then — only if
///      `split_exponent != 15` — `msb_in_token`/`lsb_in_token`
///      (`add_log2_ceil`-sized fields each). We set `split_exponent = l`,
///      the smallest `l` with `2^l >` the largest value we'll ever emit
///      (`m = perm.len() - skip`, since `end == m` is that largest value),
///      and `msb_in_token = lsb_in_token = 0`. This makes `split = 2^l`
///      exceed every value we emit, so `read_uint_prefilled` always takes
///      its `token < split` fast path and returns the token *unchanged* —
///      the entropy symbol *is* the value, no extra raw bits ever needed.
///   4. One prefix histogram (cluster 0): a `count` field
///      (`Histogram`'s `alphabet_size`) coded as a 1-bit flag then (if set)
///      `4-bit n` + `n-bit extra`, `count = 1 + 2^n + extra`; we solve this
///      backwards for our target `count = 2^l` (matching `split` above).
///
/// ## Prefix histogram format (`prefix.rs`)
///
/// `Histogram::parse` reads a 2-bit `hskip`; `hskip == 1` is a "simple"
/// mode capped at 4 total symbols (too small once a permutation has more
/// than 4 distinct Lehmer values), so we always emit `hskip = 0`
/// (`parse_complex`). `parse_complex` first builds a *meta*-code (over an
/// 18-symbol alphabet: code lengths 0..=15 plus RLE meta-symbols 16/17,
/// visited in a fixed `CODE_LENGTH_ORDER`), used to decode the actual
/// per-symbol code lengths. Its `nonzero_count == 1` special case is the
/// second crux simplification: if, across the 18 meta-loop positions,
/// exactly one (`CODE_LENGTH_ORDER[i] == l`) is given *any* nonzero code
/// length (we use `4`, an arbitrary valid placeholder — the value only
/// matters for the meta-code's own construction and is discarded once
/// `nonzero_count == 1` collapses it), the resulting `code_length_histogram`
/// is `Histogram::with_single_symbol(l)`: it always yields symbol `l` for
/// **zero bits**. Since our target *is* a uniform code length `l` for every
/// one of our `count = 2^l` real symbols, the entire per-symbol
/// code-length-building loop becomes free: each of `count` iterations reads
/// meta-symbol `l` (0 bits), sets that symbol's code length to `l`, and the
/// loop's Kraft-sum accumulator (`bitacc`) reaches exactly `1 << 15` at
/// iteration `count` (because `count == 2^l` by construction) — precisely
/// where the real decoder's loop naturally stops, matching array bounds
/// exactly with no under/overflow. The meta-loop bits we emit: 17 of the 18
/// `CODE_LENGTH_ORDER` positions get "base = 0" (`00`, decodes to length
/// `0`), and the one position equal to `l` gets "base = 4" (`01`, decodes
/// to length `4`) — 36 fixed bits, independent of the actual data.
///
/// With every symbol given the *same* code length `l` (a "complete" binary
/// code, `count * 2^-l == 1`), `Histogram::with_code_lengths` assigns
/// symbol `s` the canonical codeword `bitrev(s, l)` (`l`-bit, bit-reversed)
/// — derived from tracing `with_code_lengths`'s construction (natural index
/// order via `current_bits`, then `vec_reverse_bits`) and confirmed against
/// `jxl_bitstream::Bitstream::{peek_bits_const,consume_bits}`'s LSB-first
/// bit order (the same convention `BitReader`/`BitWriter` already use
/// elsewhere in this file — see the module doc). So encoding symbol
/// `s < 2^l` is: `w.write_bits(bitrev(s, l), l)`.
///
/// ## Putting it together
///
/// `write_permutation` emits, in order: LZ77-disabled (1 bit), a simple
/// cluster map collapsing all 8 contexts to cluster 0 (1+2 bits),
/// prefix-code selector (1 bit), one `IntegerConfig` (split_exponent = l,
/// msb/lsb = 0), one histogram `count` field solving to `2^l`, the 36-bit
/// fixed meta-code-length loop, and finally the entropy-coded data itself:
/// `end` (`= m = perm.len() - skip`) followed by `m` Lehmer varints — each a
/// direct `l`-bit codeword, since every value involved is `< 2^l` by
/// construction. No ANS state, no LZ77 state. This never has to match
/// libjxl/cjxl's own bytes — only `jxl_coding::Decoder::parse` +
/// `jxl_coding::read_permutation`'s *acceptance* of it, which
/// `permutation_oracle_roundtrip` below verifies directly against those
/// real, unmodified crates (`large_permutations_roundtrip` covers the
/// hybrid code used past 1023 elements).
///
/// The uniform code is capped at `l <= 10` (permutations up to
/// `2^10 - 1 = 1023` elements): `prefix::Histogram`'s single-level table is
/// only guaranteed (by `MAX_TOPLEVEL_BITS = 10` in `prefix.rs`) to hold a
/// uniform-length code without falling back to second-level (nested) table
/// entries. Larger permutations use a hybrid-uint code instead (see
/// [`write_permutation_hybrid`]), which only ever needs a 5-bit uniform
/// code for its tokens, so there is no size limit overall.
pub fn lehmer_encode(perm: &[u32]) -> Vec<u32> {
    // Each code is p minus how many smaller values were already used,
    // counted with a Fenwick tree: O(n log n), so frames with tens of
    // thousands of sections stay cheap.
    let n = perm.len();
    let mut used = vec![0u32; n + 1];
    let mut lehmer = Vec::with_capacity(n);
    for &p in perm {
        assert!((p as usize) < n, "lehmer_encode: perm must be a permutation of 0..perm.len()");
        let mut smaller_used = 0u32;
        let mut i = p as usize;
        while i > 0 {
            smaller_used += used[i];
            i &= i - 1;
        }
        lehmer.push(p - smaller_used);
        let mut i = p as usize + 1;
        while i <= n {
            used[i] += 1;
            i += i.isolate_lowest_one();
        }
    }
    lehmer
}

/// Inverse of [`lehmer_encode`]; matches `jxl_coding::read_permutation`'s
/// remove-from-remaining reconstruction exactly, including its "`lehmer`
/// shorter than `n`" case (the unconsumed tail of `remaining` is appended
/// in order), used when a `read_permutation` caller passes `end < size -
/// skip`.
pub fn lehmer_decode(lehmer: &[u32], n: usize) -> Vec<u32> {
    let mut remaining: Vec<u32> = (0..n as u32).collect();
    let mut perm = Vec::with_capacity(n);
    for &idx in lehmer {
        perm.push(remaining.remove(idx as usize));
    }
    perm.extend(remaining);
    perm
}

/// Mirrors the private `jxl_coding::add_log2_ceil` exactly (verified
/// against `jxl-coding-0.6.0/src/lib.rs`).
fn add_log2_ceil(x: u32) -> u32 {
    if x >= 0x8000_0000 {
        32
    } else {
        (x + 1).next_power_of_two().trailing_zeros()
    }
}

/// Smallest `l` such that `2^l > x`, i.e. the number of bits needed so that
/// `x` fits as a direct hybrid-uint token (see the module doc above).
fn bits_needed(x: u32) -> u32 {
    32 - x.leading_zeros()
}

/// Reverses the low `bits` bits of `x` (see "prefix histogram format"
/// above: a uniform-length canonical prefix code assigns symbol `s` the
/// `bits`-bit codeword `bitrev(s, bits)`).
fn bitrev(x: u32, bits: u32) -> u32 {
    if bits == 0 {
        0
    } else {
        x.reverse_bits() >> (32 - bits)
    }
}

/// Writes the single `IntegerConfig` this encoder ever emits:
/// `split_exponent = l`, `msb_in_token = lsb_in_token = 0`, against a fixed
/// `log_alphabet_size = 15` (`jxl_coding`'s prefix-code branch).
fn write_integer_config(w: &mut BitWriter, l: u32) {
    const LOG_ALPHABET_SIZE: u32 = 15;
    debug_assert!(l <= LOG_ALPHABET_SIZE);
    // split_exponent_bits = add_log2_ceil(15) = 4.
    w.write_bits(l, 4);
    if l != LOG_ALPHABET_SIZE {
        let msb_bits = add_log2_ceil(l);
        w.write_bits(0, msb_bits as usize); // msb_in_token = 0
        let lsb_bits = add_log2_ceil(l); // add_log2_ceil(l - msb_in_token), msb_in_token = 0
        w.write_bits(0, lsb_bits as usize); // lsb_in_token = 0
    }
}

/// Largest split-exponent `l` [`write_uniform_histogram`] supports without
/// needing a second-level (nested) prefix-code table (`prefix::Histogram`'s
/// single-level table is only guaranteed by `MAX_TOPLEVEL_BITS = 10` in
/// `jxl-coding`'s `prefix.rs`). Past it, [`write_permutation`] switches to
/// [`write_permutation_hybrid`].
const MAX_L: u32 = 10;

/// Writes the one prefix-code histogram (cluster 0) this encoder ever
/// emits: a uniform code length `l` over `2^l` symbols. See the module doc
/// for the meta-code trick this relies on.
fn write_uniform_histogram(w: &mut BitWriter, l: u32) {
    if l == 0 {
        // alphabet_size == 1: Histogram::parse special-cases this and reads
        // nothing further at all.
        w.write_bits(0, 1); // counts[0]: count = 1
        return;
    }
    assert!(
        l <= MAX_L,
        "permutation too large for this encoder (l={l} > {MAX_L}, see module doc)"
    );

    // counts[0] solves `count = 1 + 2^n + extra` for our target `2^l`.
    w.write_bits(1, 1);
    let target = (1u32 << l) - 1;
    let n = 31 - target.leading_zeros(); // floor(log2(target)), target >= 1
    let extra = target - (1 << n);
    w.write_bits(n, 4);
    w.write_bits(extra, n as usize);

    // Histogram::parse(count = 2^l): hskip = 0 selects parse_complex.
    w.write_bits(0, 2);

    // Meta-loop: exactly one of the 18 CODE_LENGTH_ORDER positions (the one
    // equal to `l`) gets a nonzero code length; the actual value (4) is
    // discarded by jxl_coding once nonzero_count == 1.
    const CODE_LENGTH_ORDER: [u32; 18] =
        [1, 2, 3, 4, 0, 5, 17, 6, 16, 7, 8, 9, 10, 11, 12, 13, 14, 15];
    for &idx in &CODE_LENGTH_ORDER {
        if idx == l {
            w.write_bits(1, 2); // base selector 1 -> literal 4
        } else {
            w.write_bits(0, 2); // base selector 0 -> literal 0
        }
    }
}

/// Writes one entropy-coded token: `value` must be `< 2^l` (guaranteed by
/// `write_permutation`'s choice of `l`).
fn write_token(w: &mut BitWriter, l: u32, value: u32) {
    if l == 0 {
        debug_assert_eq!(value, 0);
        return;
    }
    debug_assert!(value < (1 << l));
    w.write_bits(bitrev(value, l), l as usize);
}

/// Writes a full TOC permutation section: an LZ77-disabled, single-cluster,
/// prefix-coded `jxl_coding::Decoder` configuration (see the module doc),
/// followed by `end` (`= perm.len() - skip`) and `perm.len() - skip` Lehmer
/// values — always the *full* remaining permutation (`end` is never
/// shortened to omit an already-sorted tail; simplest-correct, not
/// smallest-output).
///
/// Up to [`MAX_L`] bits per value (permutations of at most 1023 elements)
/// this uses the uniform code described in the module doc, which is the
/// smallest option there. Larger permutations use [`write_permutation_hybrid`],
/// which has no size limit.
///
/// `perm` must be a permutation of `0..perm.len()` whose first `skip`
/// entries are the identity (`perm[i] == i` for `i < skip`) — the same
/// contract `jxl_coding::read_permutation(_, _, size, skip)` reconstructs
/// on the read side.
pub fn write_permutation(w: &mut BitWriter, perm: &[u32], skip: usize) {
    let m = perm.len() - skip;
    if bits_needed(m as u32) <= MAX_L {
        write_permutation_uniform(w, perm, skip);
    } else {
        write_permutation_hybrid(w, perm, skip);
    }
}

/// Lehmer codes of `perm[skip..]`, after checking `write_permutation`'s
/// precondition.
fn lehmer_tail(perm: &[u32], skip: usize) -> Vec<u32> {
    debug_assert!(
        perm[..skip].iter().enumerate().all(|(i, &v)| v == i as u32),
        "write_permutation: perm[..skip] must be the identity [0, 1, ..., skip - 1] \
         (the same precondition jxl_coding::read_permutation's caller must uphold)"
    );
    // Shifted down by `skip` so it's a permutation of 0..m. Lehmer codes
    // depend only on relative order, so the shift doesn't change them.
    let shifted: Vec<u32> = perm[skip..].iter().map(|&v| v - skip as u32).collect();
    lehmer_encode(&shifted)
}

/// LZ77 off, all 8 contexts on cluster 0, prefix codes (not ANS).
fn write_coder_header(w: &mut BitWriter) {
    w.write_bits(0, 1); // LZ77 disabled
    // read_clusters(num_dist=8): simple dist, nbits=0 -> all 8 contexts to
    // cluster 0.
    w.write_bits(1, 1);
    w.write_bits(0, 2);
    w.write_bits(1, 1); // use_prefix_code = true
}

/// The uniform code: hybrid-uint `split_exponent = l` (every value is a
/// token of its own) and a uniform `l`-bit prefix code over `2^l` symbols.
fn write_permutation_uniform(w: &mut BitWriter, perm: &[u32], skip: usize) {
    let lehmer = lehmer_tail(perm, skip);
    let m = lehmer.len();
    let l = bits_needed(m as u32);
    write_coder_header(w);
    write_integer_config(w, l);
    write_uniform_histogram(w, l);
    write_token(w, l, m as u32); // end
    for &lv in &lehmer {
        write_token(w, l, lv);
    }
}

/// Bits per token in [`write_permutation_hybrid`]: 32 symbols cover tokens
/// 0..=31, i.e. every value below 2^31.
const HYBRID_TOKEN_BITS: u32 = 5;

/// The unlimited code, after jxltran: hybrid-uint `split_exponent = 0`,
/// `msb_in_token = lsb_in_token = 0`. A value `v >= 1` becomes token
/// `1 + floor(log2 v)` followed by its `floor(log2 v)` low bits raw; `0` is
/// token 0. Tokens go through the same uniform prefix code as above, at
/// [`HYBRID_TOKEN_BITS`] bits each. Costs `5 + floor(log2 v)` bits per
/// value, more than the uniform code, so it is only used past its limit.
pub(crate) fn write_permutation_hybrid(w: &mut BitWriter, perm: &[u32], skip: usize) {
    let lehmer = lehmer_tail(perm, skip);
    write_coder_header(w);
    write_integer_config(w, 0);
    write_uniform_histogram(w, HYBRID_TOKEN_BITS);
    write_hybrid_value(w, lehmer.len() as u32); // end
    for &lv in &lehmer {
        write_hybrid_value(w, lv);
    }
}

fn write_hybrid_value(w: &mut BitWriter, v: u32) {
    if v == 0 {
        write_token(w, HYBRID_TOKEN_BITS, 0);
    } else {
        let n = 31 - v.leading_zeros(); // floor(log2 v)
        write_token(w, HYBRID_TOKEN_BITS, 1 + n);
        w.write_bits(v - (1 << n), n as usize);
    }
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

    /// Decodes `bytes` with the real `jxl_coding` decoder (the oracle used
    /// by every permutation test here) and checks it gives back `perm`.
    fn assert_oracle_decodes(bytes: &[u8], perm: &[u32], skip: usize) {
        use jxl_bitstream::Bitstream;
        let n = perm.len();
        let mut bs = Bitstream::new(bytes);
        let mut dec = jxl_coding::Decoder::parse(&mut bs, 8)
            .unwrap_or_else(|e| panic!("Decoder::parse failed for perm len {n}: {e}"));
        let got = jxl_coding::read_permutation(&mut bs, &mut dec, n as u32, skip as u32)
            .unwrap_or_else(|e| panic!("read_permutation failed for perm len {n}: {e}"));
        let got: Vec<u32> = got.into_iter().map(|x| x as u32).collect();
        assert!(got == perm, "round-trip mismatch for perm len {n} skip {skip}");
    }

    fn xorshift_shuffle(n: usize, mut state: u32) -> Vec<u32> {
        let mut perm: Vec<u32> = (0..n as u32).collect();
        for i in (1..n).rev() {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            perm.swap(i, state as usize % (i + 1));
        }
        perm
    }

    /// Permutations past 1023 sections (the old limit of the uniform
    /// prefix code) must encode and decode: large and progressive images
    /// used to be passed through unreordered.
    #[test]
    fn large_permutations_roundtrip() {
        for &n in &[1023usize, 1024, 1265, 4096, 50_000] {
            for perm in [(0..n as u32).rev().collect::<Vec<_>>(), xorshift_shuffle(n, 0x9e37_79b9)] {
                let mut w = BitWriter::new();
                write_permutation(&mut w, &perm, 0);
                assert_oracle_decodes(&w.finish(), &perm, 0);
            }
        }
        // skip > 0 on the large path.
        let mut perm: Vec<u32> = (0..3).collect();
        perm.extend((3..3000u32).rev());
        let mut w = BitWriter::new();
        write_permutation(&mut w, &perm, 3);
        assert_oracle_decodes(&w.finish(), &perm, 3);
    }

    /// Sizes the uniform code handles keep using it: it is smaller there
    /// (fixed `l` bits per value vs a 5-bit token plus raw bits).
    #[test]
    fn small_permutations_keep_the_compact_encoding() {
        for &n in &[67usize, 500, 1023] {
            let perm: Vec<u32> = (0..n as u32).rev().collect();
            let mut chosen = BitWriter::new();
            write_permutation(&mut chosen, &perm, 0);
            let mut hybrid = BitWriter::new();
            write_permutation_hybrid(&mut hybrid, &perm, 0);
            assert!(chosen.finish().len() < hybrid.finish().len(), "n = {n}");
        }
    }

    /// The O(n log n) Lehmer encoder matches the definition (index of each
    /// element among those not yet used).
    #[test]
    fn lehmer_encode_matches_naive() {
        fn naive(perm: &[u32]) -> Vec<u32> {
            let mut remaining: Vec<u32> = (0..perm.len() as u32).collect();
            perm.iter()
                .map(|p| {
                    let i = remaining.iter().position(|x| x == p).unwrap();
                    remaining.remove(i);
                    i as u32
                })
                .collect()
        }
        for &n in &[1usize, 2, 7, 64, 1000] {
            let perm = xorshift_shuffle(n, 0x2545_f491 ^ n as u32);
            assert_eq!(lehmer_encode(&perm), naive(&perm), "n = {n}");
        }
    }

    #[test]
    fn lehmer_roundtrip() {
        let perms: &[&[u32]] = &[&[0], &[1, 0], &[2, 0, 1, 3], &[3, 2, 1, 0], &[0, 1, 2, 3, 4, 5]];
        for p in perms {
            let l = lehmer_encode(p);
            assert_eq!(lehmer_decode(&l, p.len()), *p);
        }
    }

    /// THE ORACLE TEST: `write_permutation` output must be decodable by the
    /// real, unmodified `jxl_coding::Decoder` + `jxl_coding::read_permutation`
    /// — the exact calls `src/headers.rs` already makes on the read side.
    /// This is the single most important checkpoint in the whole plan: it's
    /// what lets us claim our encoder is bit-compatible with libjxl/jxl-oxide
    /// decoding, without ever having to match libjxl's own encoder bytes.
    #[test]
    fn permutation_oracle_roundtrip() {
        use jxl_bitstream::Bitstream;

        fn check(perm: &[u32]) {
            let mut w = BitWriter::new();
            write_permutation(&mut w, perm, 0);
            let bytes = w.finish();

            let mut bs = Bitstream::new(&bytes);
            let mut dec = jxl_coding::Decoder::parse(&mut bs, 8).unwrap_or_else(|e| {
                panic!("Decoder::parse failed for perm len {}: {e}", perm.len())
            });
            let got = jxl_coding::read_permutation(&mut bs, &mut dec, perm.len() as u32, 0)
                .unwrap_or_else(|e| {
                    panic!("read_permutation failed for perm len {}: {e}", perm.len())
                });
            let got: Vec<u32> = got.into_iter().map(|x| x as u32).collect();
            assert_eq!(got, perm, "round-trip mismatch for perm len {}", perm.len());
        }

        // Identity and reverse across a spread of sizes, including 67 (the
        // real `multigroup_permuted.jxl` fixture's section count).
        for n in [1usize, 2, 3, 8, 16, 33, 64, 67] {
            let identity: Vec<u32> = (0..n as u32).collect();
            check(&identity);
            let reverse: Vec<u32> = (0..n as u32).rev().collect();
            check(&reverse);
        }

        // A handful of pseudo-random permutations (xorshift, no external
        // `rand` dependency) at sizes matching the brief's "~8..67" range.
        let mut state: u32 = 0x1234_5678;
        let mut next_rand = move || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state
        };
        for &n in &[8usize, 12, 30, 45, 67] {
            let mut perm: Vec<u32> = (0..n as u32).collect();
            for i in (1..n).rev() {
                let j = (next_rand() as usize) % (i + 1);
                perm.swap(i, j);
            }
            check(&perm);
        }
    }

    /// Fix round 1: `permutation_oracle_roundtrip` above only ever exercised
    /// `skip = 0`, even though `write_permutation` implements and documents
    /// the general `skip > 0` case (an identity prefix `[0..skip)` excluded
    /// from Lehmer coding). Task 7 depends on that being correct, so this
    /// covers it against the same real, unmodified `jxl_coding::Decoder` +
    /// `jxl_coding::read_permutation` oracle, with the matching `skip`
    /// argument threaded through to the decoder.
    #[test]
    fn permutation_oracle_roundtrip_skip() {
        use jxl_bitstream::Bitstream;

        fn check_skip(perm: &[u32], skip: usize) {
            let mut w = BitWriter::new();
            write_permutation(&mut w, perm, skip);
            let bytes = w.finish();

            let mut bs = Bitstream::new(&bytes);
            let mut dec = jxl_coding::Decoder::parse(&mut bs, 8).unwrap_or_else(|e| {
                panic!(
                    "Decoder::parse failed for perm len {} skip {skip}: {e}",
                    perm.len()
                )
            });
            let got =
                jxl_coding::read_permutation(&mut bs, &mut dec, perm.len() as u32, skip as u32)
                    .unwrap_or_else(|e| {
                        panic!(
                            "read_permutation failed for perm len {} skip {skip}: {e}",
                            perm.len()
                        )
                    });
            let got: Vec<u32> = got.into_iter().map(|x| x as u32).collect();
            assert_eq!(
                got,
                perm,
                "round-trip mismatch for perm len {} skip {skip}",
                perm.len()
            );
        }

        // Builds an identity prefix [0, skip) followed by a genuine
        // (xorshift-shuffled) reordering of the tail [skip, n).
        fn shuffled_with_identity_prefix(n: usize, skip: usize, seed: u32) -> Vec<u32> {
            let mut perm: Vec<u32> = (0..n as u32).collect();
            let mut state = seed;
            let mut next_rand = move || {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                state
            };
            for i in ((skip + 1)..n).rev() {
                let j = skip + (next_rand() as usize) % (i - skip + 1);
                perm.swap(i, j);
            }
            perm
        }

        // skip = 1: smallest nontrivial prefix.
        for &n in &[2usize, 8, 16, 67] {
            check_skip(&shuffled_with_identity_prefix(n, 1, 0x1111_1111), 1);
        }

        // skip = 3: a genuinely multi-element identity prefix.
        for &n in &[4usize, 10, 30, 67] {
            check_skip(&shuffled_with_identity_prefix(n, 3, 0x2222_2222), 3);
        }

        // skip == len: the entire permutation is the identity prefix, so the
        // Lehmer tail is empty (m = 0) -- the degenerate `l == 0` path in
        // `write_uniform_histogram`/`write_token`.
        for &n in &[1usize, 5, 67] {
            let identity: Vec<u32> = (0..n as u32).collect();
            check_skip(&identity, n);
        }

        // Also reverse the tail explicitly (not just xorshift-shuffled) at a
        // couple of sizes, for a hand-checkable worst-case reordering.
        for &(n, skip) in &[(8usize, 1usize), (10, 3), (67, 3)] {
            let mut perm: Vec<u32> = (0..skip as u32).collect();
            perm.extend((skip..n).rev().map(|v| v as u32));
            check_skip(&perm, skip);
        }
    }
}
