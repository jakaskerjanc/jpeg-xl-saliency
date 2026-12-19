from __future__ import annotations

from pathlib import Path

import numpy as np

from . import weights

# Cap inference resolution. DeepGaze runs a full CNN forward pass, so a
# full-res multi-group image (the feature's target) is slow and memory-hungry;
# downscale the longest side to this before inference. DeepGaze was trained on
# images of about this size, and `rank_groups` upsamples the heatmap back to
# the full grid via nearest-neighbour, so the coarser heatmap costs nothing at
# the group-ranking granularity.
_MAX_SIDE = 1024

_PROVIDERS = {"cpu": "CPUExecutionProvider", "cuda": "CUDAExecutionProvider"}


class DeepGazeIIE:
    """DeepGaze IIE fixation-density model, run with onnxruntime.

    The first construction downloads and prepares the weights (see
    `jxl_saliency.models.weights`); later ones load them from the cache.
    """

    def __init__(self, device: str = "cpu", cache_dir: Path | None = None,
                 threads: int | None = None):
        import onnxruntime as ort

        if device not in _PROVIDERS:
            raise ValueError(f"device must be one of {sorted(_PROVIDERS)}, got {device!r}")
        provider = _PROVIDERS[device]
        if provider not in ort.get_available_providers():
            raise RuntimeError(
                f"onnxruntime has no {provider} here; for --device cuda install "
                "onnxruntime-gpu in place of onnxruntime")
        path = weights.ensure_model(cache_dir)
        opts = ort.SessionOptions()
        opts.log_severity_level = 3  # errors only
        if threads:
            opts.intra_op_num_threads = threads
        self.device = device
        self.session = ort.InferenceSession(str(path), opts, providers=[provider])

    @staticmethod
    def _downscale(rgb: np.ndarray) -> np.ndarray:
        h, w = rgb.shape[:2]
        longest = max(h, w)
        if longest <= _MAX_SIDE:
            return rgb
        from PIL import Image
        scale = _MAX_SIDE / longest
        new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
        img = Image.fromarray(rgb).resize((new_w, new_h), Image.BILINEAR)
        return np.asarray(img, dtype=rgb.dtype)

    def predict(self, rgb: np.ndarray) -> np.ndarray:
        """(H, W, 3) uint8 RGB -> 2-D fixation density at the downscaled size.

        The graph uses a uniform (zero) centre bias on purpose: we are trying
        to improve on the centre prior, so it must not be re-injected into the
        ranking.
        """
        rgb = self._downscale(rgb)
        x = np.ascontiguousarray(rgb.transpose(2, 0, 1))[None].astype(np.float32)
        (log_density,) = self.session.run(None, {"image": x})
        return np.exp(log_density[0].astype(np.float64))
