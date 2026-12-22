"""Can a server keep only the collapsed attention input at the CED boundary?"""
from copy import deepcopy
import torch
from ced import Prefix, Shared, attend, collapse, mix_coeff
from generate import fitted, tv


def fresh_attention(model, streams, a):
    # Start at layer 20 with no cache at all. Each run must project its own bank.
    prefix, shared = Prefix(), Shared()
    z = collapse(streams, a)
    u = attend(z, torch.arange(len(z)), 20, model.blocks[20],
               prefix, shared, model.limits, replay=False)
    state = prefix.layers[20]
    assert len(state.main) == len(state.key) == len(z)
    next_a, b, c = mix_coeff(streams, model.blocks[20].attn)
    after = c.transpose(1, 2) @ streams + b[..., None] * u[:, None]
    return z, state, shared.selected, u, next_a, after


def compare_fresh(model, x, uniform, a, ref, trace):
    z, bank, selected, out, a1, after = fresh_attention(model, x, a)
    z2, bank2, selected2, out2, a2, after2 = fresh_attention(model, uniform, a)
    for name, left, right in [
        ('input', z, z2), ('window', bank.window, bank2.window),
        ('main KV', bank.main, bank2.main), ('index key', bank.key, bank2.key),
        ('attention output', out, out2)
    ]:
        torch.testing.assert_close(left, right, rtol=0, atol=1e-12)
        print('fresh', name, 'max abs %.5g' % (left-right).abs().max())
    for attr in ('window', 'main', 'key'):
        torch.testing.assert_close(getattr(bank, attr), getattr(ref.layers[20], attr))
    assert torch.equal(selected, trace[20][2]) and torch.equal(selected, selected2)
    print('fresh selected positions equal on all', len(z), 'rows')
    print('next read coefficients max abs %.8f' % (a1-a2).abs().max())
    diff = (after-after2).abs().max()
    assert diff > 1e-6
    print('just after attention write-back max abs %.8f' % diff)
    return bank, bank2


def main():
    torch.set_num_threads(1)
    m = fitted()
    trace = {}
    ref, p = m.forward('始下雨了下雪了大雨天', trace=trace)
    x, a = trace['boundary']
    mixed = (a[..., None]*x).sum(1)
    # Two representations with the same weighted sum and the same read coefficients.
    uniform = (mixed / a.sum(-1, keepdim=True))[:, None].repeat(1, 4, 1)
    original, repeated = compare_fresh(m, x, uniform, a, p, trace)
    for label, streams, bank in [('original', x, original), ('repeated', uniform, repeated)]:
        torch.testing.assert_close(collapse(streams, a), collapse(x, a))
        t = {}
        state = deepcopy(p)
        # A replay rebuilds the windows, but reads whichever global bank we give it.
        state.layers[20] = bank
        y, q = m.forward('', state, tail=(streams, a), trace=t)
        for attr in ('window', 'main', 'key'):
            torch.testing.assert_close(getattr(q.layers[20], attr), getattr(p.layers[20], attr))
        assert torch.equal(t[20][2], trace[20][2])
        err = (t[20][-1] - trace[20][-1]).abs().max()
        print(label, 'layer20 input, window, selection match; stream max %.8f; last TV %.8f'
              % (err, tv(y[-1], ref[-1])))
        if label == 'original':
            torch.testing.assert_close(y, ref)
        else:
            assert tv(y[-1], ref[-1]) > 1e-6


if __name__ == '__main__':
    main()
