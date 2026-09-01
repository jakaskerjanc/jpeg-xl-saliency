#!/usr/bin/env bash
# Regenerate JXL test fixtures. Requires libjxl >=0.12 cjxl/djxl.
#
# Usage:
#   CJXL=/path/to/cjxl SRC=/path/to/2048px_image.jpg bash tests/fixtures/gen_fixtures.sh
#
# $CJXL   path to the cjxl binary (default: "cjxl" on PATH)
# $DJXL   path to the djxl binary (default: sibling of $CJXL, else "djxl" on PATH)
# $SRC    any >=1024px RGB image; 2048x2048 recommended so multigroup fixtures
#         genuinely span multiple 256px groups.
set -euo pipefail

CJXL="${CJXL:-cjxl}"
SRC="${SRC:-leopard.jpg}"

cjxl_dir="$(dirname "$CJXL")"
if [ -x "$cjxl_dir/djxl" ]; then
    DJXL="${DJXL:-$cjxl_dir/djxl}"
else
    DJXL="${DJXL:-djxl}"
fi

# Resolve to absolute paths (from the caller's cwd) before we cd into fixtures/.
CJXL="$(cd "$(dirname "$CJXL")" && pwd)/$(basename "$CJXL")"
DJXL="$(cd "$(dirname "$DJXL")" && pwd)/$(basename "$DJXL")"
SRC="$(cd "$(dirname "$SRC")" && pwd)/$(basename "$SRC")"

cd "$(dirname "$0")"

common="-d 3 -e 7 --lossless_jpeg=0"

# --- multi-group fixtures, straight from SRC (2048x2048 -> 8x8 = 64 groups) ---

# multi-group, container (default box format)
$CJXL "$SRC" multigroup_container.jxl $common --group_order=0

# multi-group, bare codestream (no ISOBMFF boxes)
$CJXL "$SRC" multigroup_bare.jxl $common --group_order=0 --container=0

# multi-group, already center-first permuted (exercises the existing-permutation path)
$CJXL "$SRC" multigroup_permuted.jxl $common --group_order=1 --center_x=900 --center_y=1030

# --- single-group fixture: needs a genuinely <=256px source, not just SRC + flags ---
# (cjxl has no crop/resize flag; decode SRC to PPM and crop with a tiny dependency-free
# Python helper, then encode the crop. Must NOT be reorderable -> pass-through case.)

tmpdir="$(mktemp -d)"
trap 'rm -rf "$tmpdir"' EXIT

$CJXL "$SRC" "$tmpdir/src_lossless.jxl" -d 0 --lossless_jpeg=0 -e 3 --quiet
$DJXL "$tmpdir/src_lossless.jxl" "$tmpdir/src.ppm" --quiet
python3 crop_ppm.py "$tmpdir/src.ppm" "$tmpdir/single.ppm" 896 896 256 256

$CJXL "$tmpdir/single.ppm" single_group.jxl $common --group_order=0

# --- animation fixture: two genuinely displayed frames (regression fixture
# for Task 4 fix round 1 — an animation must be rejected as
# Unsupported::MultiFrame, not silently reordered from only its last frame).
# cjxl's GIF reader failed here ("Getting pixel data failed"); a
# Pillow-written 2-frame APNG worked. Needs Pillow: `pip install pillow`.
python3 - "$tmpdir/anim.png" << 'PYEOF'
import sys
from PIL import Image

w, h = 64, 64
frame1 = Image.new("RGB", (w, h), (200, 30, 30))
frame2 = Image.new("RGB", (w, h), (30, 30, 200))
px1, px2 = frame1.load(), frame2.load()
for y in range(h):
    for x in range(w):
        px1[x, y] = ((x * 3) % 256, 30, 30)
        px2[x, y] = (30, 30, (y * 3) % 256)
frame1.save(sys.argv[1], save_all=True, append_images=[frame2], duration=100, loop=0)
PYEOF
$CJXL "$tmpdir/anim.png" animation.jxl -e 3 --lossless_jpeg=0

echo "fixtures written:"
ls -la ./*.jxl
