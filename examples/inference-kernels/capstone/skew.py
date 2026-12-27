"""Keep the long row busy with a few short neighbours. See also hardware.py."""
import math
from fixture import Plan, Scene, graph, median, options, preflight, sample, save, torch


def trial(lengths):
    s = Scene(lengths)
    widths = {f"target_{k}":math.ceil(max(s.pages)/k) for k in [3,4,6,8,12]}
    ps = {name:Plan(s,range(len(lengths)),options(w))
          for name,w in {"auto":"auto", **widths}.items()}
    t = sample({k:graph(p.fast) for k,p in ps.items()}, rounds=17)
    print(lengths, {k:median(v) for k,v in t.items()},flush=True)
    return dict(lengths=lengths, desc={k:[p.desc["width"],p.desc["tasks"]] for k,p in ps.items()}, us=t)


if __name__ == "__main__":
    with torch.inference_mode():
        preflight(1400)
        save("skew", rows=[trial([n]+[33]*k) for n,k in [(513,5),(3073,3),(3073,5),
                           (4097,7),(6145,5),(8193,5),(12289,7)]])
