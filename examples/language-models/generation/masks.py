"""Hold the task fixed. Refit it, then compare masks within each seed."""
from argparse import ArgumentParser
from collections import defaultdict
import torch
from copying import ALL, batch, train
from cache import append


@torch.no_grad()
def compare(net):
    x, target = batch(ALL)
    ref = net(x)[0][:, 2:]
    past = net(x[:, :2])[1]

    def score(z):
        return float(-z[2:].log_softmax(-1).gather(-1, target[2:, :, None]).mean())

    for mode in ("offset", "corner", "open"):
        z = append(net, x[:, 2:], past, mode)[0]
        if mode == "offset":
            torch.testing.assert_close(z, ref, atol=1e-11, rtol=1e-11)
        yield mode, int((z.argmax(-1) == ref.argmax(-1)).sum()), score(z)-score(ref), float((z-ref).abs().max())


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=32)
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("expected a positive number of initializations")
    rows = defaultdict(list)
    print("seed mode same_top/8 held_score_minus_full max_abs_logits")
    for seed in range(args.seeds):
        for mode, same, delta, err in compare(train(seed=seed)):
            rows[mode].append((same, delta, err))
            print(seed, mode, same, f"{delta:.8g}", f"{err:.8g}")
    # Ignore roundoff when counting improvements. Wrong masks need not improve.
    for mode, results in rows.items():
        print(mode, "seeds", len(results), "all top", sum(s==8 for s,_,_ in results),
              "lower by >1e-10", sum(d < -1e-10 for _,d,_ in results),
              "max abs", f"{max(e for _,_,e in results):.8g}")


if __name__ == "__main__":
    main()
