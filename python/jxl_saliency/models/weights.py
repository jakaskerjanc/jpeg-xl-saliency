"""Get the DeepGaze IIE model ready to run, without torch.

The package ships the network structure (`deepgaze2e.graph.onnx`) and a layout
(`deepgaze2e.layout.json`), but no DeepGaze weights: DeepGaze publishes none of
its code or weights under a license, so we do not redistribute them. On first
use this module

1. downloads DeepGaze's own checkpoint from its GitHub release (or reuses the
   copy torch hub already cached), and checks its sha256;
2. reads the checkpoint (a legacy, pre-zip torch pickle) with a restricted
   unpickler that only builds plain arrays, so torch is not needed;
3. writes `deepgaze2e.weights`, the raw tensors in the order and at the
   offsets the graph's external initializers expect, and checks its sha256;
4. keeps graph and weights together in the cache folder, where onnxruntime
   loads them.

Later runs find the finished folder and skip all of this.
"""
from __future__ import annotations

import collections
import hashlib
import json
import os
import pickle
import shutil
import struct
import sys
import tempfile
import time
import urllib.request
from importlib import resources
from pathlib import Path
from typing import Callable

import numpy as np

CHECKPOINT_URL = "https://github.com/matthias-k/DeepGaze/releases/download/v1.0.0/deepgaze2e.pth"
CHECKPOINT_SHA256 = "49b65724184f43a2b60426c29c12fd2b743b47ad9eb3435d3dd28e50ea4e2585"
CHECKPOINT_NAME = "deepgaze2e.pth"
GRAPH_NAME = "deepgaze2e.graph.onnx"
LAYOUT_NAME = "deepgaze2e.layout.json"
WEIGHTS_NAME = "deepgaze2e.weights"

CACHE_ENV = "JXL_SALIENCY_CACHE"


class ModelSetupError(RuntimeError):
    """The model could not be downloaded or built; the message says why."""


def _log(msg: str) -> None:
    print(f"jxl-saliency: {msg}", file=sys.stderr, flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def default_cache_dir() -> Path:
    """$JXL_SALIENCY_CACHE, else the platform's per-user cache folder."""
    env = os.environ.get(CACHE_ENV)
    if env:
        return Path(env)
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
        return base / "jxl-saliency" / "Cache"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Caches" / "jxl-saliency"
    base = os.environ.get("XDG_CACHE_HOME")
    return (Path(base) if base else Path.home() / ".cache") / "jxl-saliency"


def load_layout() -> dict:
    return json.loads(resources.files(__package__).joinpath(LAYOUT_NAME).read_text(encoding="utf-8"))


def model_dir(cache_dir: Path, layout: dict | None = None) -> Path:
    layout = layout or load_layout()
    return Path(cache_dir) / f"deepgaze2e-{layout['weights_sha256'][:12]}-{layout['graph_sha256'][:8]}"


# ------------------------------------------------------------ checkpoint reader

# Legacy torch serialization (torch/serialization.py, _legacy_save): five
# pickles -- magic number, protocol version, system info, the object (tensors
# refer to storages by persistent id), the storage keys -- then for each
# storage key an int64 element count and the raw little-endian data.
_MAGIC = 0x1950A86A20F9469CFC6C
_STORAGE_DTYPES = {
    "FloatStorage": np.float32, "DoubleStorage": np.float64, "HalfStorage": np.float16,
    "LongStorage": np.int64, "IntStorage": np.int32, "ShortStorage": np.int16,
    "CharStorage": np.int8, "ByteStorage": np.uint8, "BoolStorage": np.bool_,
}


class _TensorRef:
    __slots__ = ("storage", "offset", "shape", "stride")

    def __init__(self, storage, offset, shape, stride):
        self.storage, self.offset, self.shape, self.stride = storage, offset, tuple(shape), tuple(stride)


def _rebuild_tensor_v2(storage, offset, size, stride, *_):
    return _TensorRef(storage, offset, size, stride)


def _rebuild_parameter(data, *_):
    return data


class _CheckpointUnpickler(pickle.Unpickler):
    """Builds only dicts, numbers, strings and tensor references.

    Any other global (the usual pickle code-execution route) is refused, and
    the file's sha256 is checked before it is read at all.
    """

    def __init__(self, f):
        super().__init__(f)
        self.storage_dtypes: dict[str, type] = {}

    def find_class(self, module, name):
        if (module, name) == ("collections", "OrderedDict"):
            return collections.OrderedDict
        if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
            return _rebuild_tensor_v2
        if (module, name) == ("torch._utils", "_rebuild_parameter"):
            return _rebuild_parameter
        if module == "torch" and name in _STORAGE_DTYPES:
            return name  # a type tag inside persistent ids
        raise pickle.UnpicklingError(f"checkpoint refers to {module}.{name}, which is not allowed")

    def persistent_load(self, pid):
        # ("storage", storage type, key, location, element count[, view metadata])
        if not (isinstance(pid, tuple) and len(pid) >= 5 and pid[0] == "storage"
                and pid[1] in _STORAGE_DTYPES and (len(pid) < 6 or pid[5] is None)):
            raise pickle.UnpicklingError(f"unsupported storage reference {pid!r:.80}")
        self.storage_dtypes[pid[2]] = _STORAGE_DTYPES[pid[1]]
        return pid[2]


def read_checkpoint(path: Path) -> dict[str, np.ndarray]:
    """A legacy-format torch state_dict as read-only numpy arrays (no torch)."""
    with open(path, "rb") as f:
        def header():
            return _CheckpointUnpickler(f).load()
        if header() != _MAGIC:
            raise ModelSetupError(f"{path} is not a legacy torch checkpoint")
        header()  # protocol version
        header()  # system info
        up = _CheckpointUnpickler(f)
        state = up.load()
        keys = header()
        storages = {}
        for key in keys:
            (count,) = struct.unpack("<q", f.read(8))
            dtype = np.dtype(up.storage_dtypes[key]).newbyteorder("<")
            data = f.read(count * dtype.itemsize)
            if len(data) != count * dtype.itemsize:
                raise ModelSetupError(f"{path} is truncated")
            storages[key] = np.frombuffer(data, dtype=dtype)
    out = {}
    for name, t in state.items():
        buf = storages[t.storage]
        out[name] = np.lib.stride_tricks.as_strided(
            buf[t.offset:], shape=t.shape, strides=tuple(s * buf.itemsize for s in t.stride),
            writeable=False)
    return out


# ----------------------------------------------------------------- downloading

def _torch_hub_checkpoint() -> Path | None:
    hub = os.environ.get("TORCH_HOME")
    base = Path(hub) if hub else Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "torch"
    p = base / "hub" / "checkpoints" / CHECKPOINT_NAME
    return p if p.is_file() else None


def download(url: str, dest: Path, sha256: str, *, what: str = "file",
             log: Callable[[str], None] = _log, attempts: int = 3) -> Path:
    """Download `url` to `dest`, logging progress, and check its sha256."""
    dest = Path(dest)
    part = dest.with_name(dest.name + ".part")
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(url, timeout=60) as r, open(part, "wb") as f:
                total = int(r.headers.get("Content-Length") or 0)
                done, shown, t0 = 0, -1, time.monotonic()
                while chunk := r.read(1 << 20):
                    f.write(chunk)
                    done += len(chunk)
                    pct = done * 100 // total if total else -1
                    if total and pct // 10 > shown:  # every 10 %
                        shown = pct // 10
                        rate = done / max(time.monotonic() - t0, 1e-6) / 1e6
                        log(f"  {what}: {pct:3d}% of {total / 1e6:.0f} MB ({rate:.1f} MB/s)")
            got = sha256_file(part)
            if got != sha256:
                raise ModelSetupError(f"{url}: sha256 {got} does not match the expected {sha256}")
            os.replace(part, dest)
            return dest
        except (OSError, ModelSetupError) as e:
            part.unlink(missing_ok=True)
            if attempt == attempts:
                raise ModelSetupError(f"could not download {url}: {e}") from e
            log(f"  download failed ({e}); retrying ({attempt + 1}/{attempts})")
            time.sleep(2 * attempt)
    raise AssertionError("unreachable")


def find_or_download_checkpoint(work_dir: Path, *, log: Callable[[str], None] = _log) -> Path:
    """The DeepGaze IIE checkpoint: torch hub's copy if it has the right hash,
    else a fresh download into `work_dir`."""
    hub = _torch_hub_checkpoint()
    if hub is not None and sha256_file(hub) == CHECKPOINT_SHA256:
        log(f"using the DeepGaze checkpoint already in {hub.parent}")
        return hub
    log(f"downloading DeepGaze IIE weights from {CHECKPOINT_URL} "
        f"(one time, about 420 MB)")
    return download(CHECKPOINT_URL, Path(work_dir) / CHECKPOINT_NAME, CHECKPOINT_SHA256,
                    what=CHECKPOINT_NAME, log=log)


# -------------------------------------------------------------------- building

def write_weights(state: dict[str, np.ndarray], layout: dict, dest: Path) -> None:
    """Write the weights file the graph expects and check it against the layout."""
    h = hashlib.sha256()
    with open(dest, "wb") as f:
        for t in layout["tensors"]:
            arr = state.get(t["key"])
            want_dtype = np.dtype(t["dtype"]).newbyteorder("<")
            if arr is None or list(arr.shape) != t["shape"] or arr.dtype != want_dtype:
                raise ModelSetupError(f"checkpoint tensor {t['key']!r} does not match the "
                                      f"model layout")
            if f.tell() != t["offset"]:
                raise ModelSetupError("model layout offsets are not contiguous")
            raw = np.ascontiguousarray(arr).tobytes()
            if len(raw) != t["nbytes"]:
                raise ModelSetupError(f"tensor {t['key']!r} has the wrong size")
            f.write(raw)
            h.update(raw)
    if h.hexdigest() != layout["weights_sha256"]:
        raise ModelSetupError("built weights do not match the expected sha256")


def build_model(cache_dir: Path | None = None, *, checkpoint: Path | None = None,
                log: Callable[[str], None] = _log) -> Path:
    """Return the folder holding graph and weights, building it if needed."""
    cache_dir = Path(cache_dir) if cache_dir is not None else default_cache_dir()
    layout = load_layout()
    final = model_dir(cache_dir, layout)
    if (final / WEIGHTS_NAME).is_file() and (final / GRAPH_NAME).is_file():
        return final
    cache_dir.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=".build-", dir=cache_dir))
    try:
        if checkpoint is None:
            checkpoint = find_or_download_checkpoint(work, log=log)
        elif sha256_file(checkpoint) != CHECKPOINT_SHA256:
            raise ModelSetupError(f"{checkpoint} is not the DeepGaze IIE release checkpoint")
        log("preparing the model (one time)")
        state = read_checkpoint(checkpoint)
        write_weights(state, layout, work / WEIGHTS_NAME)
        del state
        graph = resources.files(__package__).joinpath(GRAPH_NAME)
        with resources.as_file(graph) as g:
            shutil.copyfile(g, work / GRAPH_NAME)
        (work / CHECKPOINT_NAME).unlink(missing_ok=True)  # only the built weights are kept
        try:
            os.replace(work, final)
        except OSError:
            if not (final / WEIGHTS_NAME).is_file():  # not a concurrent build
                raise
        log(f"model ready in {final}")
        return final
    finally:
        shutil.rmtree(work, ignore_errors=True)


def ensure_model(cache_dir: Path | None = None, **kw) -> Path:
    """Path of the ONNX graph, its weights alongside, ready for onnxruntime."""
    return build_model(cache_dir, **kw) / GRAPH_NAME
