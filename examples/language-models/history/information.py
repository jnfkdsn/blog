"""Exact empirical conditional entropy and mean KL on the 162 first-record questions."""
import json
from collections import defaultdict
from math import isclose
import torch
from window import Decoder, data, here, last, reachable


def decompose(keys, target, logq):
    groups = defaultdict(list)
    for row, key in enumerate(keys.tolist()):
        groups[tuple(key)].append(row)
    h = kl = 0.
    for rows in groups.values():
        p = torch.bincount(target[rows], minlength=logq.size(1)).double() / len(rows)
        used = p > 0
        # No other input can affect this score. Verify before using one row per class.
        q = logq[rows[0]]
        torch.testing.assert_close(logq[rows], q.expand(len(rows), -1), atol=1e-12, rtol=0)
        mass = len(rows) / len(target)
        h -= mass * float(p[used] @ p[used].log())
        kl += mass * float(p[used] @ (p[used].log() - q[used]))
    nll = -float(logq.gather(1, target[:, None]).mean())
    assert isclose(h+kl, nll, abs_tol=1e-12)
    return len(groups), h, kl, nll


@torch.no_grad()
def run():
    torch.set_num_threads(1)
    raw = json.loads((here.parent / "transformer/results/state.json").read_text())
    net = Decoder().double().eval()
    net.load_state_dict({k: torch.tensor(v, dtype=torch.double) for k,v in raw.items()})
    rows = torch.tensor(list(data()))
    rows = rows[rows[:, 0]//3 == rows[:, 7]-10]
    x, y = rows[:, :8], rows[:, 8]
    assert len(x.unique(dim=0)) == len(y) == 162
    print("windows visible groups H KL NLL correct/162 (nats, full vocabulary)")
    for widths in ((4,4), (5,5), (8,4), (4,8), (8,8)):
        pos = reachable(7, widths)
        lp = last(net, x, widths).log_softmax(-1)
        n, h, kl, nll = decompose(x[:, pos], y, lp)
        print(widths, pos, n, *(f"{a:.8f}" for a in (h, kl, nll)), int((lp.argmax(-1)==y).sum()))


if __name__ == "__main__":
    run()
