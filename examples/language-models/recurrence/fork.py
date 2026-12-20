"""Return to a shared prefix after appending one branch. All lengths count tokens."""
import argparse
from pathlib import Path

import torch
from safetensors import safe_open
from backbone import SHARD, IDS, diff, inputs, forward, tv


@torch.inference_mode()
def run(folder):
    torch.set_num_threads(4)
    tokens = inputs(folder)
    root, a, b, forced = IDS[:8], IDS[8:], [97753, 110675], [108618]
    print("shared", tokens.decode(root), "A", tokens.decode(a),
          "B", tokens.decode(b), "then", tokens.decode(forced))
    with safe_open(str(folder / SHARD), framework="pt") as file:
        whole, _, gold = forward(file, root+b+forced)
        _, initial, _ = forward(file, root)
        _, used, _ = forward(file, a, initial)
        _, earlier, _ = forward(file, root[:6])
        _, replayed, _ = forward(file, root[6:], earlier)
        # Rewind full-attention KV to length eight. Leave recurrent layers at length ten.
        stale = []
        for i,(x,y) in enumerate(used):
            if i%4 == 3:
                assert torch.equal(x[:8],initial[i][0]) and torch.equal(y[:8],initial[i][1])
                stale.append((x[:8].clone(), y[:8].clone()))
            else:
                stale.append((x,y))
        for name,cache in (("snapshot@8",initial), ("replay 6+2",replayed), ("KV only",stale)):
            # Identify whether the recurrent history agrees *before* computing branch B.
            print(name, "entry max errors by type",
                  [max(diff(initial[i][j],cache[i][j]) for i in range(24) if (i%4==3)==full)
                   for full in (False,True) for j in (0,1)])
            out,branch,path = forward(file,b,cache)
            y,_,_ = forward(file,forced,branch)
            gap = tv(whole[8:],torch.cat((out,y)))
            print("block 0",diff(gold[0][8:10],path[0]), "TV on B and next",
                  [f"{d:.7g}" for d in gap], "top on B", out[-1].argmax().item())
            if name != "KV only":
                assert gap.max() < .001
            else:
                assert gap.max() > .01


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    run(parser.parse_args().model)
