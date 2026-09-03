from __future__ import annotations

import numpy as np


class DeepGazeIIE:
    """DeepGaze IIE fixation-density model. Requires: pip install 'jxl-saliency[deepgaze]'."""

    def __init__(self, device: str = "cpu"):
        try:
            import torch
            import deepgaze_pytorch
        except ImportError as e:
            raise ImportError(
                "DeepGaze IIE needs the ML extra: pip install 'jxl-saliency[deepgaze]'"
            ) from e
        self._torch = torch
        self.device = device
        self.model = deepgaze_pytorch.DeepGazeIIE(pretrained=True).to(device).eval()

    def predict(self, rgb: np.ndarray) -> np.ndarray:
        torch = self._torch
        h, w = rgb.shape[:2]
        # Uniform (zero) centerbias on purpose: we are trying to improve on the center
        # prior, so we do not want to re-inject it into the ranking.
        centerbias = np.zeros((h, w), dtype=np.float32)
        img_t = torch.tensor(
            np.ascontiguousarray(rgb.transpose(2, 0, 1))[None],
            dtype=torch.float32, device=self.device,
        )
        cb_t = torch.tensor(centerbias[None], device=self.device)
        with torch.no_grad():
            log_density = self.model(img_t, cb_t)
        return torch.exp(log_density)[0, 0].cpu().numpy().astype(np.float64)
