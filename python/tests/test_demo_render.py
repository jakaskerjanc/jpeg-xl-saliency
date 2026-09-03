import shutil
from pathlib import Path
import pytest

FIX = Path(__file__).parents[2] / "tests" / "fixtures"

@pytest.mark.skipif(shutil.which("djxl") is None, reason="needs libjxl >=0.12 djxl")
def test_render_emits_frames(tmp_path):
    import sys
    sys.path.insert(0, str(Path(__file__).parents[2] / "demo"))
    from render_progressive import render
    frames = render(FIX / "multigroup_container.jxl", tmp_path, steps=6)
    assert len(frames) >= 1
    assert all(p.exists() for p in frames)
