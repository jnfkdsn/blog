"""Compare forward, states and two-row continuation with a local framework.py trace."""
import argparse
from pathlib import Path

import torch
from safetensors import safe_open
from backbone import SHARD, IDS, forward, diff, tv


@torch.inference_mode()
def run(folder, trace):
    torch.set_num_threads(4)
    ref = torch.load(trace, map_location="cpu", weights_only=True)
    with safe_open(str(folder / SHARD), framework="pt") as file:
        y, cache, layers = forward(file, IDS)
        gaps = [diff(row, ref["layers"][i]) for i, row in enumerate(layers)]
        states = (cache[0][0].T, cache[0][1], cache[3][0].transpose(0,1), cache[3][1].transpose(0,1))
        print("block 0..23 max", [f"{err:.5g}" for err in gaps])
        print("state errors", [f"{diff(x, z[0]):.5g}" for x, z in zip(states, ref["state"])])
        print("whole logits max", diff(y,ref["logits"]), "max TV", float(tv(y,ref["logits"]).max()))
        assert tv(y,ref["logits"]).max() < .001
        _, cached, _ = forward(file, IDS[:8])
        for keep in (True, False):
            before = [s if keep or i%4==3 else None for i,s in enumerate(cached)]
            z, _, path = forward(file, IDS[8:], before)
            print("retained recurrent history", keep, "vs framework two-row path",
                  "block0", diff(path[0], ref["appended0"]), "logits", diff(z,ref["append"]),
                  "TV", [f"{d:.6g}" for d in tv(z,ref["append"])])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    run(args.model, args.trace)
