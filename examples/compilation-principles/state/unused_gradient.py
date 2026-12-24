"""PyTorch eager. Compare what the inference guard excludes, never enable it for training."""
from itertools import product
from pathlib import Path
import sys

import torch
from torch.fx import symbolic_trace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "transform"))
from fx_shift import Interval, prepare, rewrite, single


def train(fn, row, offsets, *, existing_grad=False):
    # Each comparison starts with fresh leaf tensors and optimizer state.
    x = torch.tensor([row], dtype=torch.float32, requires_grad=True)
    c = torch.tensor(offsets, dtype=torch.float32).view(2, 1).requires_grad_()
    opt = torch.optim.SGD([c], lr=0.25, weight_decay=0.5, foreach=False)
    if existing_grad:
        c.grad = torch.zeros_like(c)
    y = fn(x, c)
    (y.square().sum() / 2).backward()
    grad = None if c.grad is None else c.grad.tolist()
    opt.step()
    return y.tolist(), x.grad.tolist(), grad, c.tolist()


def main():
    print(torch.__version__, "eager CPU FP32")
    args = ((1, 2), (2, 1), Interval(0, 1), Interval(-3, 2))
    guarded = prepare(single, *args)
    candidate = rewrite(symbolic_trace(single), *args)
    assert candidate is not None
    for fn, name, existing in ((single, "source", False),
                               (candidate, "candidate without guard", False),
                               (candidate, "candidate with existing zero", True)):
        y, dx, dc, after = train(fn, (0, 1), (2, -3), existing_grad=existing)
        assert y == [[-1, 0], [-1, 0]] and dx == [[-2, 2]]
        if fn is single or existing:
            assert dc == [[0], [0]] and after == [[1.75], [-2.625]]
        else:
            assert dc is None and after == [[2], [-3]]
        print(name, "y", y, "dx", dx, "dc", dc, "after", after)
    total = changed = 0
    for row in product(range(2), repeat=2):
        for offsets in product(range(-3, 3), repeat=2):
            x = torch.tensor([row], dtype=torch.float32)
            c = torch.tensor(offsets, dtype=torch.float32).view(2, 1)
            assert guarded(x, c)[0] == "rewritten"
            for a, b in ((True, False), (False, True), (True, True)):
                assert guarded(x.requires_grad_(a), c.requires_grad_(b))[0] == "original"
            source = train(single, row, offsets)
            bypass = train(candidate, row, offsets)
            assert source[:2] == bypass[:2]
            assert source[2] == [[0.0], [0.0]] and bypass[2] is None
            assert (source[3] != bypass[3]) == (offsets != (0, 0))
            total += 1
            changed += source[3] != bypass[3]
    print(total, "cases: y and dx equal;", changed, "different c updates")


if __name__ == "__main__":
    main()
