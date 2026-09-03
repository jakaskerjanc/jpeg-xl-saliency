from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from jxl_saliency.bench import _decode_partial  # noqa: E402


def render(file_path, out_dir, steps: int = 12) -> list[Path]:
    data = Path(file_path).read_bytes()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n = len(data)
    frames: list[Path] = []
    for s in range(1, steps + 1):
        gray = _decode_partial(data[: max(1, int(n * s / steps))])
        if gray is None:
            continue
        p = out_dir / f"frame_{s:02d}.png"
        Image.fromarray(gray.astype("uint8")).save(p)
        frames.append(p)
    return frames


if __name__ == "__main__":
    out = render(sys.argv[1], sys.argv[2])
    print(f"wrote {len(out)} frames to {sys.argv[2]}")
