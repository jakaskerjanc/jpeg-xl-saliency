"""Write legacy_checkpoint.pth: a tiny state_dict in torch's legacy (pre-1.6,
non-zip) format -- the format of DeepGaze's checkpoint -- for the torch-free
reader in jxl_saliency.models.weights. Needs torch (`uv sync --group deepgaze-torch`).

Covers float32 and int64 storages, a tensor at a storage offset, two tensors
sharing one storage, and a non-contiguous (transposed) view.
"""
from collections import OrderedDict
from pathlib import Path

import torch

base = torch.arange(24, dtype=torch.float32).reshape(4, 6) / 4
state = OrderedDict(
    weight=base,                               # contiguous
    tail=base.view(-1)[18:],                   # offset into the same storage
    transposed=base.t(),                       # strides (1, 6)
    steps=torch.tensor([3, -1, 7], dtype=torch.int64),
    scalar=torch.tensor(2.5),
)
torch.save(state, Path(__file__).with_name("legacy_checkpoint.pth"),
           _use_new_zipfile_serialization=False)
