"""One frozen LFM2 router, not an end-to-end model. Read only local bytes."""

import hashlib
import sys
from pathlib import Path

import torch
from trial_files import save

REV = "7ed1404fdf502a5446c1b67d4fe1533158d6f2ad"
FILES = {
    "gate.weight": (
        1216471352,
        1216602424,
        torch.bfloat16,
        "b98f60b6d5a714abd9ffab716cf0646ede99bec8a2f84bcdbdcaa380616821ba",
    ),
    "expert_bias": (
        81336,
        81464,
        torch.float32,
        "25fcbb6c26ce2bf4a327a3fe7011b29c7207594e2d3a7851886da2de82cba409",
    ),
}


def local(folder, name):
    start, stop, dtype, digest = FILES[name]
    shard = folder / "model-00001-of-00004.safetensors"
    if shard.exists():
        with shard.open("rb") as f:
            f.seek(start)
            data = f.read(stop - start)
    else:
        data = (folder / name).read_bytes()
    assert len(data) == stop - start and hashlib.sha256(data).hexdigest() == digest
    return torch.frombuffer(bytearray(data), dtype=dtype).double()


def run(folder, output):
    gate = local(folder, "gate.weight").view(32, 2048)
    bias = local(folder, "expert_bias")
    # Control input correlation. No claim about actual language-model hidden states.
    row = torch.arange(1, 9, dtype=torch.float64)[:, None]
    col = torch.arange(1, 2049, dtype=torch.float64)[None, :]
    x = torch.cos(col * row / 31) + torch.sin(col * (row + 1) / 13)
    x = x / x.square().mean(dim=1, keepdim=True).sqrt()
    scores = torch.sigmoid(x @ gate.T) + bias
    assert (scores.sort(descending=True).values[:, 3:5].diff(dim=1) < 0).all()
    record = dict(
        revision=REV,
        layer=2,
        torch=str(torch.__version__),
        device="cpu",
        dtype="float64",
        scores=scores.tolist(),
    )
    save(output, record)
    print(scores.topk(4).indices)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
