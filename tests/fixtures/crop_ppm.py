#!/usr/bin/env python3
"""Crop a binary P6 PPM to WxH starting at (x0, y0). No third-party deps.

Used by gen_fixtures.sh to build a small (<=256px) single-group source image
from the shared multi-group source, without needing PIL/ImageMagick.
"""
import sys


def read_ppm(path):
    with open(path, "rb") as f:
        data = f.read()
    assert data[:2] == b"P6", "expected binary PPM (P6)"
    idx = 2
    tokens = []
    while len(tokens) < 3:
        while data[idx:idx + 1].isspace():
            idx += 1
        if data[idx:idx + 1] == b"#":
            while data[idx:idx + 1] != b"\n":
                idx += 1
            continue
        start = idx
        while not data[idx:idx + 1].isspace():
            idx += 1
        tokens.append(int(data[start:idx]))
    w, h, maxval = tokens
    assert maxval == 255, "only 8-bit PPM supported"
    idx += 1  # single whitespace separator before pixel data
    pixels = data[idx:idx + w * h * 3]
    assert len(pixels) == w * h * 3, f"short pixel data: {len(pixels)} != {w * h * 3}"
    return w, h, pixels


def crop(w, h, pixels, x0, y0, cw, ch):
    assert x0 + cw <= w and y0 + ch <= h, "crop out of bounds"
    out = bytearray(cw * ch * 3)
    for row in range(ch):
        src_off = ((y0 + row) * w + x0) * 3
        dst_off = row * cw * 3
        out[dst_off:dst_off + cw * 3] = pixels[src_off:src_off + cw * 3]
    return bytes(out)


def write_ppm(path, w, h, pixels):
    with open(path, "wb") as f:
        f.write(f"P6\n{w} {h}\n255\n".encode())
        f.write(pixels)


if __name__ == "__main__":
    src, dst, x0, y0, cw, ch = sys.argv[1:7]
    x0, y0, cw, ch = int(x0), int(y0), int(cw), int(ch)
    w, h, pixels = read_ppm(src)
    cropped = crop(w, h, pixels, x0, y0, cw, ch)
    write_ppm(dst, cw, ch, cropped)
    print(f"cropped {src} ({w}x{h}) -> {dst} ({cw}x{ch}) at ({x0},{y0})")
