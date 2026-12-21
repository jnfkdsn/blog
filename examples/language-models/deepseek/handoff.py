"""Can a server keep only the collapsed attention input at the CED boundary?"""
from copy import deepcopy
import torch
from ced import collapse
from generate import fitted, tv


def main():
    torch.set_num_threads(1)
    m = fitted()
    trace = {}
    ref, p = m.forward('始下雨了下雪了大雨天', trace=trace)
    x, a = trace['boundary']
    mixed = (a[..., None]*x).sum(1)
    # Two representations with the same weighted sum and the same read coefficients.
    uniform = (mixed / a.sum(-1, keepdim=True))[:, None].repeat(1, 4, 1)
    for label, streams in [('original', x), ('repeated', uniform)]:
        torch.testing.assert_close(collapse(streams, a), collapse(x, a))
        t = {}
        y, q = m.forward('', deepcopy(p), tail=(streams, a), trace=t)
        for attr in ('window', 'main', 'key'):
            torch.testing.assert_close(getattr(q.layers[20], attr), getattr(p.layers[20], attr))
        torch.testing.assert_close(t[20][2], trace[20][2])
        err = (t[20][-1] - trace[20][-1]).abs().max()
        print(label, 'layer20 input, window, selection match; stream max %.8f; last TV %.8f'
              % (err, tv(y[-1], ref[-1])))
        if label == 'original':
            torch.testing.assert_close(y, ref)
        else:
            assert tv(y[-1], ref[-1]) > 1e-6


if __name__ == '__main__':
    main()
