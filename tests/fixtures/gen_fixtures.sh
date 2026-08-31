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

echo "fixtures written:"
ls -la ./*.jxl
