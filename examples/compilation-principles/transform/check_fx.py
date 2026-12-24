"""Optional checks with torch installed. These do not grade the independent task."""
from itertools import product

import torch
from torch.fx import symbolic_trace

from fx_shift import B, Interval, prepare, rewrite, peak, pair, single
from fx_region import after_rewrite, extract


def reverse(x, c):
    t = x + c
    return t, t - t.amax(dim=1, keepdim=True)


def axis(x, c):
    t = x + c
    return t - t.amax(dim=0, keepdim=True)


def different(x, c):
    t = x + c
    return t - x.amax(dim=1, keepdim=True)


def check():
    bounds = Interval(-8, 8)
    tests = 0
    for fn in (single, pair, peak, reverse):
        for m, r, n in product(range(4), range(4), (1, 3, 5)):
            x = (torch.arange(m*n, dtype=torch.float32) - 7).view(m, n)
            c = torch.arange(r, dtype=torch.float32).view(r, 1)
            run = prepare(fn, tuple(x.shape), tuple(c.shape), bounds, bounds)
            if m != r and 1 not in (m, r):
                for f in (fn, run):
                    try:
                        f(x, c)
                    except RuntimeError:
                        continue
                    raise AssertionError("incompatible shapes should fail")
            else:
                expected = fn(x, c)
                path, out = run(x, c)
                assert path == "rewritten"
                torch.testing.assert_close(out, expected, atol=0, rtol=0)
                for result in ((out,) if fn is single else out):
                    if result.numel():
                        before = [a.clone() for a in ([out] if fn is single else out)]
                        idx = 0 if fn is single or result is out[0] else 1
                        before[idx][0, 0] = 91
                        result[0, 0] = 91
                        torch.testing.assert_close([out] if fn is single else list(out), before)
                        torch.testing.assert_close(fn(x, c), expected)
                        torch.testing.assert_close(run(x, c)[1], expected)
            tests += 1
    print(tests, "shape and return combinations")
    for fn in (different, axis):
        assert rewrite(symbolic_trace(fn), (1, 2), (1, 1), bounds, bounds) is None
    x = torch.tensor([[0., 1.]])
    run = prepare(single, (1, 2), (1, 1), bounds, bounds)
    for c in (torch.tensor([[B * 1.]]), torch.tensor([[1.5]]), torch.tensor([[0., -1.]]),
              torch.tensor([[float("nan")]]), torch.tensor([[1.]], dtype=torch.float64)):
        path, value = run(x, c)
        assert path == "original"
        torch.testing.assert_close(value, single(x, c), equal_nan=True)
    assert prepare(single, (1, 2), (1, 1), bounds, Interval(0, B))(x, torch.zeros(1, 1))[0] == "original"
    for fn in (single, pair):
        for mask in range(1, 8):
            ids = [i for i in range(3) if mask & (1 << i)]
            gm = extract(fn, ids)
            assert (gm is None) == (ids == [0, 2])
            if gm is not None:
                b = torch.tensor([1., -2.])
                torch.testing.assert_close(gm(x, b), fn(x, b), atol=0, rtol=0)
    print("unmatched graphs, guards and 14 FX cuts OK")
    after_rewrite()


if __name__ == "__main__":
    check()
