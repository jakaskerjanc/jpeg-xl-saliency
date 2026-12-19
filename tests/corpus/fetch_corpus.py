#!/usr/bin/env python3
"""(Re)build the real-world test corpus from Wikimedia Commons.

The corpus images are committed; this script exists so the set can be rebuilt,
audited or extended. Tests never call it.

    python tests/corpus/fetch_corpus.py            # download + write manifest.json
    python tests/corpus/fetch_corpus.py --verify   # re-download, report sha256 drift

Selection lives in selection.json: one entry per image with the Commons file
title, a coverage `slot`, and `target_width` (null = full original). Optional:
`grayscale: true` (store as 8-bit grayscale) and `exif_orientation: N` (store
the pixels rotated and tag them, like a phone photo).

Commons only serves a fixed set of thumbnail widths (e.g. a 257 px request
gets the 330 px file), so a thumbnail is fetched at the next standard width up
and resized locally to the exact target (`resized_locally: true`).
"""
from __future__ import annotations

import argparse
import hashlib
import html
import io
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
SELECTION = HERE / "selection.json"
MANIFEST = HERE / "manifest.json"
API = "https://commons.wikimedia.org/w/api.php"
UA = "jxl-saliency-corpus-fetch/1.0"
JPEG_QUALITY = 92

# Pillow rotation that, combined with the EXIF tag, still *displays* upright.
_STORE_ROTATION = {3: Image.Transpose.ROTATE_180, 6: Image.Transpose.ROTATE_90,
                   8: Image.Transpose.ROTATE_270}


def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    attempts = 8
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            # Commons rate-limits anonymous clients (429 + Retry-After seconds).
            if e.code != 429 or attempt == attempts - 1:
                raise
            wait = int(e.headers.get("Retry-After") or 0) or 5 * (attempt + 1)
            print(f"  rate limited, waiting {wait + 1} s", file=sys.stderr)
            time.sleep(wait + 1)
    raise AssertionError("unreachable")


def _imageinfo(title: str, width: int | None) -> dict:
    q = {"action": "query", "format": "json", "titles": title, "prop": "imageinfo",
         "iiprop": "url|size|mime|extmetadata"}
    if width:
        q["iiurlwidth"] = str(width)
    page = next(iter(json.loads(_get(f"{API}?{urllib.parse.urlencode(q)}"))["query"]["pages"].values()))
    if "imageinfo" not in page:
        raise SystemExit(f"not found on Commons: {title}")
    return page["imageinfo"][0]


def _meta(info: dict, key: str) -> str:
    raw = info.get("extmetadata", {}).get(key, {}).get("value", "")
    return html.unescape(re.sub(r"<[^>]+>", "", raw)).strip()


def _slug(title: str) -> str:
    stem = title.removeprefix("File:").rsplit(".", 1)[0]
    ascii_ = stem.encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", "-", ascii_).strip("-")[:40].rstrip("-")


def build_one(index: int, sel: dict) -> tuple[str, bytes, dict]:
    target = sel.get("target_width")
    info = _imageinfo(sel["title"], target)
    if info.get("mime") != "image/jpeg":
        raise SystemExit(f"{sel['title']}: not a JPEG ({info.get('mime')})")
    src_url = info["thumburl"] if target else info["url"]
    data = _get(src_url)
    im = Image.open(io.BytesIO(data))
    im.load()
    if im.mode not in ("RGB", "L"):
        raise SystemExit(f"{sel['title']}: unsupported mode {im.mode} (CMYK etc. not allowed)")

    edits = []
    if target and im.width != target:
        h = round(im.height * target / im.width)
        im = im.resize((target, h), Image.Resampling.LANCZOS)
        edits.append(f"resized to {target}x{h} (Commons served {Image.open(io.BytesIO(data)).size[0]} px)")
    if sel.get("grayscale") and im.mode != "L":
        im = im.convert("L")
        edits.append("converted to grayscale")
    orientation = int(sel.get("exif_orientation", 1))
    if orientation != 1:
        im = im.transpose(_STORE_ROTATION[orientation])
        edits.append(f"pixels rotated and tagged EXIF orientation {orientation}")

    if edits:
        exif = Image.Exif()
        if orientation != 1:
            exif[0x0112] = orientation
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=JPEG_QUALITY, exif=exif.tobytes())
        data = buf.getvalue()

    name = f"{index:02d}-{_slug(sel['title'])}.jpg"
    entry = {
        "file": name,
        "width": im.width,
        "height": im.height,
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "source_page": info.get("descriptionurl", ""),
        "download_url": src_url.split("?")[0],
        "author": _meta(info, "Artist"),
        "license": _meta(info, "LicenseShortName"),
        "license_url": _meta(info, "LicenseUrl"),
        "content": sel["content"],
        "slot": sel["slot"],
        "resized_locally": any(e.startswith("resized") for e in edits),
        "exif_orientation": orientation,
        "local_edits": edits,
    }
    return name, data, entry


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--verify", action="store_true",
                    help="re-download and compare against manifest.json; write nothing")
    args = ap.parse_args(argv)

    selection = json.loads(SELECTION.read_text(encoding="utf-8"))
    old = {e["file"]: e for e in json.loads(MANIFEST.read_text(encoding="utf-8"))["images"]} if args.verify else {}
    entries, mismatches = [], 0
    for i, sel in enumerate(selection, 1):
        name, data, entry = build_one(i, sel)
        print(f"{name}: {entry['width']}x{entry['height']} {entry['bytes'] / 1e6:.2f} MB {entry['license']}")
        if args.verify:
            if old.get(name, {}).get("sha256") != entry["sha256"]:
                mismatches += 1
                print(f"  MISMATCH: sha256 differs from manifest (Commons or Pillow changed)")
        else:
            (HERE / name).write_bytes(data)
            entries.append(entry)
        time.sleep(3)

    if args.verify:
        print(f"{mismatches} mismatch(es)")
        return 1 if mismatches else 0
    keep = {e["file"] for e in entries}
    for stale in HERE.glob("[0-9][0-9]-*.jpg"):
        if stale.name not in keep:
            stale.unlink()
    MANIFEST.write_text(json.dumps({"images": entries}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {len(entries)} images, {sum(e['bytes'] for e in entries) / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
