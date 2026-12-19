"""Export DeepGaze IIE to the weight-free ONNX graph that ships in the package.

Maintainers only; needs the deepgaze-torch dependency group (`uv sync --group deepgaze-torch`).

    .venv/bin/python tools/export_deepgaze_onnx.py

writes, into python/jxl_saliency/models/:

  deepgaze2e.graph.onnx   the network structure. Every weight is an *external*
                          initializer pointing into `deepgaze2e.weights`; the
                          graph itself holds no DeepGaze parameters.
  deepgaze2e.layout.json  for each initializer: the DeepGaze state_dict key,
                          dtype, shape and byte offset in `deepgaze2e.weights`,
                          plus the sha256 of the source checkpoint and of the
                          finished weights file.

At run time `jxl_saliency.models.weights` downloads DeepGaze's own checkpoint
from its GitHub release, writes `deepgaze2e.weights` from it using the layout
(no torch needed) and checks both hashes. DeepGaze publishes no license, so
this repository never contains or redistributes its weights.

The export patches three shape-dependent spots in deepgaze_pytorch so one graph
serves every image size. The maths is unchanged; `--check` compares the
exported model against the unpatched torch model.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]
OUT_DIR = REPO / "python" / "jxl_saliency" / "models"
sys.path.insert(0, str(REPO / "python"))

from jxl_saliency.models import weights as W  # noqa: E402

PREFIX = "m."  # parameter names in the exported graph are "m." + state_dict key


# --------------------------------------------------------------- export patches

def _gaussian_filter_1d(tensor, dim, sigma, truncate=4, kernel_size=None,
                        padding_mode="replicate", padding_value=0.0):
    """Separable Gaussian blur along `dim` (2 or 3) of a (B, 1, H, W) tensor.

    Same result as deepgaze_pytorch.layers.gaussian_filter_1d. The kernel size
    is a Python int fixed at load time (sigma is a trained constant) instead of
    a tensor converted to numpy on every call, which the exporter cannot trace.
    """
    k = int(kernel_size)
    grid = torch.arange(k, dtype=tensor.dtype, device=tensor.device) - (k - 1) / 2
    kernel = torch.exp(-0.5 * (grid / sigma) ** 2)
    kernel = kernel / kernel.sum()
    pad = math.ceil((k - 1) / 2)
    if dim == 2:
        t = F.pad(tensor, (0, 0, pad, pad), padding_mode, padding_value)
        return F.conv2d(t, kernel.view(1, 1, k, 1))
    if dim == 3:
        t = F.pad(tensor, (pad, pad, 0, 0), padding_mode, padding_value)
        return F.conv2d(t, kernel.view(1, 1, 1, k))
    raise ValueError(f"unsupported dim {dim}")


def _layernorm_forward(self, x):
    """Layer norm over (C, H, W) with per-channel scale and shift, broadcast.

    deepgaze_pytorch repeats the per-channel parameters to (C, H, W) with
    repeat_interleave and calls F.layer_norm, which fixes H and W in the graph.
    """
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    var = ((x - mean) ** 2).mean(dim=(1, 2, 3), keepdim=True)
    y = (x - mean) / torch.sqrt(var + self.eps)
    if self.weight is not None:
        y = y * self.weight.view(1, -1, 1, 1)
    if self.bias is not None:
        y = y + self.bias.view(1, -1, 1, 1)
    return y


def _mixture_forward(self, x, centerbias, x_hist=None, y_hist=None, durations=None):
    """DeepGazeIIIMixture.forward for DeepGaze IIE (no scanpath input).

    The readout size `ceil(H / downsample / readout_factor)` becomes integer
    arithmetic, which the exporter records as graph ops instead of a constant.
    """
    h, w = x.shape[2], x.shape[3]
    x = F.interpolate(x, scale_factor=1 / self.downsample, recompute_scale_factor=False)
    x = self.features(x)
    f = self.downsample * self.readout_factor
    readout = [(h + f - 1) // f, (w + f - 1) // f]
    x = torch.cat([F.interpolate(item, readout) for item in x], dim=1)
    preds = []
    for sal, fix, fin in zip(self.saliency_networks, self.fixation_selection_networks,
                             self.finalizers):
        preds.append(fin(fix((sal(x), None)), centerbias)[:, None])
    preds = torch.cat(preds, dim=1) - np.log(len(self.saliency_networks))
    return preds.logsumexp(dim=1, keepdim=True)


def _patch():
    import deepgaze_pytorch.layers as L
    import deepgaze_pytorch.modules as M
    L.gaussian_filter_1d = _gaussian_filter_1d
    L.LayerNorm.forward = _layernorm_forward
    M.DeepGazeIIIMixture.forward = _mixture_forward
    return L


class _Exportable(torch.nn.Module):
    """(1, 3, H, W) float32 RGB 0..255 -> (1, H, W) log fixation density,
    uniform centre bias (see models/deepgaze.py for why)."""

    def __init__(self, model):
        super().__init__()
        self.m = model

    def forward(self, img):
        return self.m(img, torch.zeros_like(img[:, 0]))[:, 0]


def _load_patched():
    import deepgaze_pytorch
    L = _patch()
    model = deepgaze_pytorch.DeepGazeIIE(pretrained=True).eval()
    for mod in model.modules():
        if isinstance(mod, L.GaussianFilterNd) and mod.kernel_size is None:
            mod.kernel_size = int(2 * math.ceil(mod.truncate * float(mod.sigma.detach())) + 1)
    return model


# ---------------------------------------------------------------------- export

def export(out_dir: Path, checkpoint: Path) -> None:
    import onnx
    from onnx import numpy_helper

    ckpt_sha = W.sha256_file(checkpoint)
    if ckpt_sha != W.CHECKPOINT_SHA256:
        sys.exit(f"{checkpoint}: sha256 {ckpt_sha} is not the DeepGaze release "
                 f"checkpoint ({W.CHECKPOINT_SHA256})")
    state = W.read_checkpoint(checkpoint)  # the run-time reader, not torch.load

    model = _Exportable(_load_patched()).eval()
    x = torch.rand(1, 3, 384, 512) * 255
    with tempfile.TemporaryDirectory() as td:
        full = Path(td) / "full.onnx"
        with torch.no_grad():
            # TorchScript exporter: no constant folding and the model's own
            # (eval) mode, so every initializer is one state_dict tensor,
            # unchanged (no Conv+BatchNorm fusion).
            torch.onnx.export(model, (x,), str(full), dynamo=False,
                              input_names=["image"], output_names=["log_density"],
                              dynamic_axes={"image": {2: "H", 3: "W"},
                                            "log_density": {1: "H", 2: "W"}},
                              opset_version=17, do_constant_folding=False,
                              training=torch.onnx.TrainingMode.PRESERVE)
        graph = onnx.load(str(full))

    tensors, offset = [], 0
    h = hashlib.sha256()
    for init in graph.graph.initializer:
        if not init.name.startswith(PREFIX):
            sys.exit(f"initializer {init.name!r} is not a model parameter")
        key = init.name[len(PREFIX):]
        arr = numpy_helper.to_array(init)
        src = state.get(key)
        if src is None or src.shape != arr.shape or not np.array_equal(src, arr):
            sys.exit(f"initializer {init.name!r} is not the checkpoint tensor {key!r}")
        raw = np.ascontiguousarray(arr).astype(arr.dtype.newbyteorder("<"), copy=False).tobytes()
        h.update(raw)
        tensors.append({"key": key, "dtype": arr.dtype.str.lstrip("<>|="),
                        "shape": list(arr.shape), "offset": offset, "nbytes": len(raw)})
        # Strip the data: the initializer now points into the weights file.
        init.ClearField("raw_data")
        for field in ("float_data", "int32_data", "int64_data", "double_data"):
            init.ClearField(field)
        init.data_location = onnx.TensorProto.EXTERNAL
        del init.external_data[:]
        for k, v in (("location", W.WEIGHTS_NAME), ("offset", str(offset)),
                     ("length", str(len(raw)))):
            e = init.external_data.add()
            e.key, e.value = k, v
        offset += len(raw)

    graph.producer_name = "jxl-saliency tools/export_deepgaze_onnx.py"
    out_dir.mkdir(parents=True, exist_ok=True)
    graph_path = out_dir / W.GRAPH_NAME
    onnx.save(graph, str(graph_path))
    layout = {
        "format": 1,
        "checkpoint_url": W.CHECKPOINT_URL,
        "checkpoint_sha256": ckpt_sha,
        "weights_name": W.WEIGHTS_NAME,
        "weights_nbytes": offset,
        "weights_sha256": h.hexdigest(),
        "graph_sha256": W.sha256_file(graph_path),
        "tensors": tensors,
    }
    (out_dir / W.LAYOUT_NAME).write_text(json.dumps(layout, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {graph_path} ({graph_path.stat().st_size / 1e6:.1f} MB, "
          f"{len(tensors)} external tensors, {offset / 1e6:.0f} MB of weights)")


# ----------------------------------------------------------------------- check

def check(checkpoint: Path, images: list[Path]) -> None:
    """Build the run-time model from the shipped graph and compare it with the
    unpatched torch model on `images`."""
    import deepgaze_pytorch
    from PIL import Image
    from jxl_saliency.models.deepgaze import DeepGazeIIE as Runtime
    from jxl_saliency.saliency import rank_groups

    ref = deepgaze_pytorch.DeepGazeIIE(pretrained=True).eval()  # before _patch()
    with tempfile.TemporaryDirectory() as cache:
        W.build_model(Path(cache), checkpoint=checkpoint)
        rt = Runtime(cache_dir=Path(cache))
        worst = 0.0
        for p in images:
            rgb = np.asarray(Image.open(p).convert("RGB"))
            small = Runtime._downscale(rgb)
            x = torch.from_numpy(np.ascontiguousarray(small.transpose(2, 0, 1))[None].astype(np.float32))
            with torch.no_grad():
                want = torch.exp(ref(x, torch.zeros(1, *small.shape[:2])))[0, 0].double().numpy()
            got = rt.predict(rgb)
            diff = float(np.abs(np.log(want) - np.log(got)).max())
            worst = max(worst, diff)
            hh, ww = rgb.shape[:2]
            a, b = rank_groups(want, ww, hh), rank_groups(got, ww, hh)
            k = min(8, len(a))
            print(f"{p.name}: {ww}x{hh} max |dlog| {diff:.1e}, top-{k} groups "
                  f"{'match' if a[:k] == b[:k] else 'DIFFER'}")
            if a[:k] != b[:k]:
                sys.exit("ONNX model ranks groups differently from torch")
        print(f"ok: worst max |dlog density| {worst:.1e}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--checkpoint", type=Path,
                    help="deepgaze2e.pth (default: torch hub cache, else download)")
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--check", nargs="*", type=Path, metavar="IMAGE",
                    help="instead of exporting, compare the shipped graph with torch "
                         "on these images (default: a few corpus photos)")
    args = ap.parse_args()
    ckpt = args.checkpoint or W.find_or_download_checkpoint(Path(tempfile.gettempdir()))
    if args.check is not None:
        imgs = args.check or sorted((REPO / "tests" / "corpus").glob("*.jpg"))[::4]
        check(ckpt, imgs)
    else:
        export(args.out, ckpt)


if __name__ == "__main__":
    main()
