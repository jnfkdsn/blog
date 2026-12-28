"""Materialize a small, real output projection from a local two-step run."""

import os
import json
from pathlib import Path
from time import perf_counter_ns
import torch

root = Path(os.environ["RUN_DIR"])
root.mkdir(parents=True, exist_ok=True)
torch.backends.cuda.matmul.allow_tf32 = False
torch.set_num_threads(2)


def build():
    from safetensors import safe_open

    run = Path(os.environ["STEPS"])
    q = Path(os.environ["Q3"])
    batch = torch.load(run / "replay.pt", map_location="cpu", weights_only=True)
    rows = json.loads((run / "steps.json").read_text())["replay"]
    x = torch.cat([t["hidden"][r["take"]] for r, t in zip(rows, batch, strict=True)]).float()
    assert x.shape == (4, 2048)
    name = "model.embed_tokens.weight"
    shard = json.loads((q / "model.safetensors.index.json").read_text())["weight_map"][name]
    with safe_open(str(q / shard), framework="pt") as f:
        ids = list(range(1021)) + [6602, 26081, 12095]
        w = f.get_tensor(name)[ids].float()
    torch.save(dict(x=x, w=w, ids=ids), root / "inputs.pt")
    print(x.shape, w.shape)


def fixture():
    return torch.load(root / "inputs.pt", map_location="cpu", weights_only=True)


def inputs(data, n):
    x = data["x"][torch.arange(n) % 4].cuda()
    b = torch.zeros((n, 1024), device="cuda")
    b[:, 0] = -10
    return x, b


def timed(f):
    torch.cuda.synchronize()
    t = perf_counter_ns()
    y = f()
    torch.cuda.synchronize()
    return y, (perf_counter_ns() - t) / 1e6


def store(name, d):
    d.update(torch=str(torch.__version__), gpu=torch.cuda.get_device_name())
    (root / (name + ".json")).write_text(json.dumps(d, allow_nan=False, indent=1) + "\n")


def verify(y, ref, ids):
    torch.testing.assert_close(y, ref, atol=2e-4, rtol=1e-5)
    assert torch.equal(y.argmax(-1), ref.argmax(-1))
    return dict(
        max_diff=float((y - ref).abs().max()), tokens=[ids[i] for i in y.argmax(-1).tolist()]
    )


if __name__ == "__main__":
    build()
