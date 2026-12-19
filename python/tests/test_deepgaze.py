from pathlib import Path

import numpy as np
import pytest

FIX = Path(__file__).parents[2] / "tests" / "fixtures"


def test_downscale_caps_longest_side():
    # _downscale is a plain staticmethod (no model load). Guards the
    # OOM-avoidance fix: a large image must be shrunk so the longest side
    # <= _MAX_SIDE before inference.
    from jxl_saliency.models.deepgaze import DeepGazeIIE, _MAX_SIDE

    big = np.zeros((3000, 1500, 3), dtype=np.uint8)
    out = DeepGazeIIE._downscale(big)
    assert max(out.shape[:2]) == _MAX_SIDE
    assert out.dtype == np.uint8
    # aspect ratio preserved (2:1 tall)
    assert out.shape[0] == 2 * out.shape[1]

    small = np.zeros((256, 256, 3), dtype=np.uint8)
    assert DeepGazeIIE._downscale(small) is small  # untouched below the cap


def test_unknown_device_is_rejected():
    from jxl_saliency.models.deepgaze import DeepGazeIIE
    with pytest.raises(ValueError, match="device"):
        DeepGazeIIE(device="tpu")


# The real model: downloads DeepGaze's checkpoint once (~420 MB) into the
# cache ($JXL_SALIENCY_CACHE or the platform cache folder). Run with -m model.

@pytest.fixture(scope="module")
def model():
    from jxl_saliency.models.deepgaze import DeepGazeIIE
    return DeepGazeIIE(device="cpu")


@pytest.mark.model
@pytest.mark.parametrize("shape", [(256, 256), (300, 517), (1500, 700)])
def test_predict_returns_density_at_downscaled_size(model, shape):
    rgb = (np.random.default_rng(0).random((*shape, 3)) * 255).astype(np.uint8)
    hm = model.predict(rgb)
    assert hm.shape == model._downscale(rgb).shape[:2]
    assert np.isfinite(hm).all() and (hm > 0).all()
    assert hm.sum() == pytest.approx(1.0, rel=1e-3)  # a probability density


@pytest.mark.model
def test_cli_end_to_end_with_real_model(tmp_path, capsys):
    import json
    from jxl_saliency import cli
    out = tmp_path / "out"
    src = tmp_path / "in"
    src.mkdir()
    for name in ("multigroup_container.jxl", "single_group.jxl"):
        (src / name).write_bytes((FIX / name).read_bytes())
    assert cli.main([str(src), str(out), "--json", "--min-benefit", "0"]) == 0
    rows = [json.loads(l) for l in capsys.readouterr().out.splitlines()]
    assert rows[-1]["summary"]["files"] == 2 and rows[-1]["summary"]["failed"] == 0
    assert sorted(p.name for p in out.iterdir()) == ["multigroup_container.jxl", "single_group.jxl"]
