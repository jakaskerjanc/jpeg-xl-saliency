//! Test-only oracle: decode a `.jxl` file to interleaved 8-bit RGBA using
//! `jxl-oxide` (an independent Rust decoder), so round-trip tests can assert
//! pixel-identity against our own reorderer without trusting our own code.
//!
//! # Real jxl-oxide 0.11.x API (verified against the installed 0.11.4 source,
//! not the approximate API sketched in the task brief)
//!
//! - `JxlImage::builder().read(reader) -> Result<JxlImage>` parses the header.
//! - `JxlImage::render_frame(keyframe_index) -> Result<Render>` renders a frame.
//! - `Render::stream() -> ImageStream` builds an interleaved-channel stream
//!   (color channels, plus black/alpha extra channels if present; alpha is
//!   included unless `stream_no_alpha()` is used). `ImageStream::channels()`
//!   reports how many channels are interleaved per pixel — 3 for opaque RGB
//!   source images (our fixtures have no alpha channel), 4 if alpha exists.
//!   There is no `image_all_channels()...to_rgba8()` helper in this version;
//!   `image_all_channels()` returns a `FrameBuffer` of *all* extra channels
//!   (not just RGBA) as planar-ish f32 data with no built-in 8-bit RGBA
//!   packer, so `stream()` is the right primitive here instead.
//! - `ImageStream::write_to_buffer<Sample>(&mut self, buf: &mut [Sample]) -> usize`
//!   writes pixel-interleaved samples directly, where `Sample` may be `f32`,
//!   `u16`, or `u8` (`FrameBufferSample`). For `u8` it rescales the internal
//!   float sample range to `[0, 255]` with rounding — exactly the 8-bit RGBA
//!   packing we need, so no manual float->u8 conversion is required.
//!
//! Since fixtures are opaque RGB (no alpha extra channel), `decode_rgba` pads
//! a synthetic fully-opaque alpha byte (`255`) after every RGB triple to
//! satisfy the fixed `(w, h, rgba8)` contract.

use jxl_oxide::JxlImage;
use std::path::PathBuf;

pub fn load_fixture(name: &str) -> Vec<u8> {
    let mut p = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    p.push("tests/fixtures");
    p.push(name);
    std::fs::read(&p).unwrap_or_else(|e| panic!("read {p:?}: {e}"))
}

/// Fully decode a complete `.jxl` file to interleaved 8-bit RGBA. Test-only oracle.
pub fn decode_rgba(data: &[u8]) -> (u32, u32, Vec<u8>) {
    let image = JxlImage::builder()
        .read(std::io::Cursor::new(data))
        .expect("parse jxl header");
    let render = image.render_frame(0).expect("render frame 0");

    let mut stream = render.stream();
    let width = stream.width();
    let height = stream.height();
    let channels = stream.channels() as usize;
    assert!(
        channels == 3 || channels == 4,
        "unsupported channel count: {channels}"
    );

    let mut interleaved = vec![0u8; width as usize * height as usize * channels];
    let written = stream.write_to_buffer(&mut interleaved);
    assert_eq!(written, interleaved.len(), "short write from jxl-oxide stream");

    if channels == 4 {
        return (width, height, interleaved);
    }

    // No alpha channel in source: pad to RGBA with a fully-opaque alpha byte.
    // M4 final-review fix: `as_chunks` (clippy's suggested replacement for a
    // const-sized `chunks_exact`) is still nightly-only as of this crate's
    // MSRV, so keep `chunks_exact` and silence the lint locally instead of
    // depending on an unstable API.
    let mut rgba = Vec::with_capacity(width as usize * height as usize * 4);
    #[allow(clippy::chunks_exact_to_as_chunks)]
    for px in interleaved.chunks_exact(3) {
        rgba.extend_from_slice(px);
        rgba.push(255);
    }
    (width, height, rgba)
}

/// Fully decode a complete `.jxl` file to interleaved 8-bit RGBA with
/// jxl-rs (the `jxl` crate), the decoder used by Chrome and Firefox. A second
/// independent oracle next to [`decode_rgba`]: our TOC encoder relies on a
/// rarely used single-symbol prefix code that at least one other parser
/// (jxltran) gets wrong, so browser compatibility is checked directly.
pub fn decode_rgba_jxlrs(data: &[u8]) -> (u32, u32, Vec<u8>) {
    use jxl::api::{Event, JxlDecoder, JxlDecoderOptions, JxlOutputBuffer, JxlPixelFormat};

    let mut decoder = JxlDecoder::new(JxlDecoderOptions::default());
    let mut input: &[u8] = data;
    let mut size = (0usize, 0usize);
    let mut pixels: Vec<u8> = Vec::new();
    let mut frame: Option<Vec<u8>> = None;
    loop {
        let event = {
            let mut bufs: Vec<JxlOutputBuffer> = if pixels.is_empty() {
                Vec::new()
            } else {
                vec![JxlOutputBuffer::new(&mut pixels, size.1, size.0 * 4)]
            };
            let out = if bufs.is_empty() { None } else { Some(&mut bufs[..]) };
            decoder.process(&mut input, out, None).expect("jxl-rs decode")
        };
        match event {
            Event::BasicInfo => {
                let info = decoder.basic_info().expect("basic info");
                size = info.size;
                let n_extra = info.extra_channels.len();
                decoder
                    .set_pixel_format(JxlPixelFormat::rgba8(n_extra))
                    .expect("set pixel format");
                pixels = vec![0u8; size.0 * size.1 * 4];
            }
            Event::FrameHeader => {}
            Event::FrameComplete { .. } => {
                if frame.is_none() {
                    frame = Some(pixels.clone());
                }
            }
            Event::Complete => break,
            Event::NeedMoreInput { size_hint } => {
                panic!("jxl-rs: unexpected end of input ({size_hint})")
            }
        }
    }
    (size.0 as u32, size.1 as u32, frame.expect("jxl-rs decoded no frame"))
}
