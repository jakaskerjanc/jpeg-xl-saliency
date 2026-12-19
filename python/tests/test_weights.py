"""DeepGaze weights setup: torch-free checkpoint reader, download, build, cache."""
import hashlib
import io
import json
import pickle
import struct
from pathlib import Path

import numpy as np
import pytest

from jxl_saliency.models import weights as W

FIX = Path(__file__).parents[2] / "tests" / "fixtures"
CKPT = FIX / "legacy_checkpoint.pth"  # see tests/fixtures/gen_legacy_checkpoint.py


# ------------------------------------------------------------------- reader

def test_reads_legacy_checkpoint_like_torch():
    sd = W.read_checkpoint(CKPT)
    base = np.arange(24, dtype=np.float32).reshape(4, 6) / 4
    assert list(sd) == ["weight", "tail", "transposed", "steps", "scalar"]
    np.testing.assert_array_equal(sd["weight"], base)
    np.testing.assert_array_equal(sd["tail"], base.reshape(-1)[18:])
    np.testing.assert_array_equal(sd["transposed"], base.T)
    np.testing.assert_array_equal(sd["steps"], np.array([3, -1, 7], dtype=np.int64))
    assert sd["scalar"].shape == () and float(sd["scalar"]) == 2.5
    assert sd["weight"].dtype == np.float32 and sd["steps"].dtype == np.int64
    assert not sd["weight"].flags.writeable


def _legacy_file(obj_pickle: bytes) -> bytes:
    """A legacy checkpoint whose object pickle is `obj_pickle`."""
    head = b"".join(pickle.dumps(x, protocol=2) for x in (W._MAGIC, 1001, {}))
    return head + obj_pickle + pickle.dumps([], protocol=2)


class _Evil:
    def __reduce__(self):
        return (print, ("pwned",))


def test_reader_refuses_arbitrary_globals(tmp_path, capsys):
    p = tmp_path / "evil.pth"
    p.write_bytes(_legacy_file(pickle.dumps({"x": _Evil()}, protocol=2)))
    with pytest.raises(pickle.UnpicklingError, match=r"\.print, which is not allowed"):
        W.read_checkpoint(p)
    assert "pwned" not in capsys.readouterr().out


def test_reader_rejects_non_checkpoint(tmp_path):
    p = tmp_path / "x.pth"
    p.write_bytes(pickle.dumps(12345, protocol=2))
    with pytest.raises(W.ModelSetupError, match="not a legacy torch checkpoint"):
        W.read_checkpoint(p)


def test_reader_rejects_truncated(tmp_path):
    p = tmp_path / "t.pth"
    p.write_bytes(CKPT.read_bytes()[:-8])
    with pytest.raises(W.ModelSetupError, match="truncated"):
        W.read_checkpoint(p)


# --------------------------------------------------------- weights + layout

def _layout_for(sd, keys):
    tensors, off, h = [], 0, hashlib.sha256()
    for k in keys:
        raw = np.ascontiguousarray(sd[k]).tobytes()
        tensors.append({"key": k, "dtype": sd[k].dtype.str.lstrip("<>|="),
                        "shape": list(sd[k].shape), "offset": off, "nbytes": len(raw)})
        off += len(raw)
        h.update(raw)
    return {"format": 1, "weights_nbytes": off, "weights_sha256": h.hexdigest(),
            "graph_sha256": "0" * 64, "tensors": tensors}


def test_write_weights_in_layout_order(tmp_path):
    sd = W.read_checkpoint(CKPT)
    layout = _layout_for(sd, ["transposed", "steps"])
    W.write_weights(sd, layout, tmp_path / "w")
    data = (tmp_path / "w").read_bytes()
    assert data == np.ascontiguousarray(sd["transposed"]).tobytes() + sd["steps"].tobytes()


def test_write_weights_checks_shape_and_hash(tmp_path):
    sd = W.read_checkpoint(CKPT)
    layout = _layout_for(sd, ["weight"])
    bad_shape = json.loads(json.dumps(layout))
    bad_shape["tensors"][0]["shape"] = [6, 4]
    with pytest.raises(W.ModelSetupError, match="does not match the model layout"):
        W.write_weights(sd, bad_shape, tmp_path / "w")
    bad_hash = dict(layout, weights_sha256="0" * 64)
    with pytest.raises(W.ModelSetupError, match="sha256"):
        W.write_weights(sd, bad_hash, tmp_path / "w")


def test_build_model_once_then_cached(tmp_path, monkeypatch):
    sd = W.read_checkpoint(CKPT)
    layout = _layout_for(sd, ["weight", "steps"])
    monkeypatch.setattr(W, "load_layout", lambda: layout)
    monkeypatch.setattr(W, "CHECKPOINT_SHA256", W.sha256_file(CKPT))
    logs = []
    d = W.build_model(tmp_path, checkpoint=CKPT, log=logs.append)
    assert d == W.model_dir(tmp_path, layout)
    assert W.sha256_file(d / W.WEIGHTS_NAME) == layout["weights_sha256"]
    assert (d / W.GRAPH_NAME).stat().st_size > 1_000_000  # the shipped graph
    assert sorted(p.name for p in tmp_path.iterdir()) == [d.name]  # no build leftovers

    def no_download(*a, **k):
        raise AssertionError("must not download again")

    monkeypatch.setattr(W, "find_or_download_checkpoint", no_download)
    assert W.build_model(tmp_path, log=logs.append) == d


def test_build_model_rejects_wrong_checkpoint(tmp_path):
    with pytest.raises(W.ModelSetupError, match="not the DeepGaze IIE release checkpoint"):
        W.build_model(tmp_path, checkpoint=CKPT, log=lambda m: None)
    assert not any(tmp_path.iterdir())


# ------------------------------------------------------------------ download

def test_download_checks_sha256(tmp_path):
    src = tmp_path / "src.bin"
    src.write_bytes(b"x" * 3_000_000)
    good = hashlib.sha256(src.read_bytes()).hexdigest()
    logs = []
    out = W.download(src.as_uri(), tmp_path / "dl.bin", good, log=logs.append)
    assert out.read_bytes() == src.read_bytes()
    assert any("100%" in l for l in logs)

    with pytest.raises(W.ModelSetupError, match="does not match"):
        W.download(src.as_uri(), tmp_path / "bad.bin", "0" * 64, log=lambda m: None,
                   attempts=1)
    assert not (tmp_path / "bad.bin").exists()
    assert not (tmp_path / "bad.bin.part").exists()


def test_reuses_torch_hub_checkpoint(tmp_path, monkeypatch):
    hub = tmp_path / "torch" / "hub" / "checkpoints"
    hub.mkdir(parents=True)
    (hub / W.CHECKPOINT_NAME).write_bytes(CKPT.read_bytes())
    monkeypatch.setenv("TORCH_HOME", str(tmp_path / "torch"))
    monkeypatch.setattr(W, "CHECKPOINT_SHA256", W.sha256_file(CKPT))
    monkeypatch.setattr(W, "download", lambda *a, **k: pytest.fail("downloaded"))
    assert W.find_or_download_checkpoint(tmp_path, log=lambda m: None) == hub / W.CHECKPOINT_NAME


def test_cache_dir_env_override(monkeypatch, tmp_path):
    monkeypatch.setenv(W.CACHE_ENV, str(tmp_path / "c"))
    assert W.default_cache_dir() == tmp_path / "c"


# ------------------------------------------------------ the shipped model

def test_shipped_layout_matches_shipped_graph():
    layout = W.load_layout()
    from importlib import resources
    graph = resources.files("jxl_saliency.models").joinpath(W.GRAPH_NAME)
    with resources.as_file(graph) as g:
        assert W.sha256_file(g) == layout["graph_sha256"]
    assert layout["checkpoint_sha256"] == W.CHECKPOINT_SHA256
    off = 0
    for t in layout["tensors"]:
        assert t["offset"] == off
        assert t["nbytes"] == np.dtype(t["dtype"]).itemsize * int(np.prod(t["shape"], dtype=np.int64))
        off += t["nbytes"]
    assert off == layout["weights_nbytes"]
