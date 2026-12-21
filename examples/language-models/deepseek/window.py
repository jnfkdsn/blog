"""Decoder replay with exactly the same encoder outputs and global memory."""
from copy import deepcopy
from fractions import Fraction as F

import torch
from generate import fitted, tv


def mean_path(values):
    for _ in range(2):
        values = [(x + values[i-1])/2 if i else x for i, x in enumerate(values)]
    return values[-1]


def main():
    torch.set_num_threads(1)
    ramp = list(map(F, [4, 0, 0]))
    print('two width-2 layers', mean_path(ramp), mean_path(ramp[-2:]))
    zero = [F(0)]
    shifted = list(map(F, [0, 4, 0]))
    assert mean_path(ramp+zero) == mean_path(ramp[-2:]+zero) == 0
    assert mean_path(shifted+zero) == mean_path(shifted[-2:]+zero) == 1
    assert mean_path(shifted[-1:]+zero) == 0
    print('given next input 0: shifted impulse, old rows 2/1',
          mean_path(shifted[-2:]+zero), mean_path(shifted[-1:]+zero))
    m = fitted()
    text = '始' + '下雨了下雪了大雨天'*8
    trace = {}
    full, state = m.forward(text, trace=trace)
    future, _ = m.forward('雪', deepcopy(state))
    print('length', len(text), 'window', m.limits.window)
    for n in (1, 4, 7, 16, 31, 60, 61, len(text)):
        out = {}
        tail = tuple(x[-n:] for x in trace['boundary'])
        logits, rebuilt = m.forward('', deepcopy(state), tail=tail, trace=out)
        assert torch.equal(state.layers[20].main, rebuilt.layers[20].main)
        assert torch.equal(state.layers[20].key, rebuilt.layers[20].key)
        earliest = None
        for i in range(20, 40):
            err = float((trace[i][-1][-1] - out[i][-1][-1]).abs().max())
            if err > 1e-9 and earliest is None:
                earliest = i
            if n >= 1 + (i-19)*(m.limits.window-1):
                assert err < 1e-9
        radius = 20*(m.limits.window - 1)
        if n >= radius:
            skip = int(n == radius)  # oldest slot will be overwritten before reading
            for a, b in zip(rebuilt.layers[20:], state.layers[20:]):
                torch.testing.assert_close(a.window[skip:], b.window[skip:], atol=1e-10, rtol=1e-9)
        after, _ = m.forward('雪', rebuilt)
        print('tail %2d   first %s   last TV %.8g   next TV %.8g' %
              (n, earliest, tv(full[-1], logits[-1]), tv(future, after)))
        if n == 4:
            assert earliest == 21 and tv(full[-1], logits[-1]) > 1e-8
        if n >= radius + 1:
            torch.testing.assert_close(logits[-1], full[-1])
        if n >= radius:
            torch.testing.assert_close(after, future)


if __name__ == '__main__':
    main()
