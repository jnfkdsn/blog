"""Cross-check the model adapter with FP32 and a different attention implementation."""

import sys
from pathlib import Path

import torch
from capture_dense import REV, Forward, Group, fill, load, tokens
from trial_files import save


@torch.inference_mode()
def main(folder, out):
    torch.set_num_threads(2)
    net = load(folder, device="cpu", dtype=torch.float32, attention="eager")
    ids = tokens(0, 2, 129, device="cpu")
    gold = net(ids, use_cache=False, logits_to_keep=1).logits[:, -1]
    g = Group.allocate(net, ids)
    fill(net, g, 128, 128)
    got = Forward([(g, 128, 129)])(net)
    tv = (got.softmax(-1) - gold.softmax(-1)).abs().sum(-1) / 2
    assert tv.max() < 1e-4
    record = dict(
        revision=REV,
        torch=str(torch.__version__),
        device="cpu",
        dtype="float32",
        tv=tv.tolist(),
        step=got.argmax(-1).tolist(),
        full=gold.argmax(-1).tolist(),
        max_logit=float((got - gold).abs().max()),
    )
    save(out, record)
    print(record)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
