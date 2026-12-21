"""Fit only a readout, then sample from the 40-block teaching network."""
import torch
from ced import ALPHABET, Model, D

REPORTS = ['下雨了']*3 + ['下雨'] + ['下雪了']*2 + ['大雨天']*2


def fitted():
    m = Model()
    # Frozen features. Repeated reports occur as often as in chapter 1.
    m.head = torch.eye(D, dtype=torch.float64)
    features = {s: m.forward('始'+s)[0] for s in sorted(set(REPORTS))}
    x = torch.cat([features[s] for s in REPORTS])
    y = torch.tensor([ALPHABET.index(c) for s in REPORTS for c in s+'止'])
    w = x.new_zeros(D, 7, requires_grad=True)
    for i in range(400):
        loss = torch.nn.functional.cross_entropy(x @ w, y)
        grad, = torch.autograd.grad(loss, w)
        with torch.no_grad():
            w -= .25 * grad
    m.head = w.detach()
    return m


def tv(la, lb):
    return float((la.softmax(-1) - lb.softmax(-1)).abs().sum(-1).max() / 2)


def draw(logits, gen):
    p = logits.float().softmax(-1)
    return int((p / torch.empty_like(p).exponential_(1, generator=gen)).argmax())


def main():
    torch.set_num_threads(1)
    model = fitted()
    chunk = prefix = '始下'
    logits, p = model.forward(chunk)
    print('vocab', ALPHABET[:-1])
    print('p(next | 始下)', *['%.6f' % v for v in logits[-1].softmax(0)])
    v, _ = model.forward(prefix, same_stage=True)
    print('same-stage read instead of previous-stage, TV %.8f' % tv(logits[-1], v[-1]))
    gen = torch.Generator().manual_seed(3)
    for _ in range(6):
        token = ALPHABET[draw(logits[-1], gen)]
        print('input', chunk, 'prefix', prefix, 'cached', p.length, 'draw', token)
        if token == '止':
            break
        chunk = token
        logits, p = model.forward(chunk, p)
        prefix += chunk
        torch.testing.assert_close(logits[-1], model.forward(prefix)[0][-1])
    # One longer input, so a change of index is possible.
    trace = {}
    line = '始下雨了下雪了大雨天'
    all_logits, state = model.forward(line, trace=trace)
    changed, _ = model.forward(line[:-1] + '雪')
    torch.testing.assert_close(all_logits[:-1], changed[:-1])
    print('future substitution: prefix identical within tolerance, last TV %.6f' %
          tv(all_logits[-1], changed[-1]))
    for i in (2, 14, 20, 24, 25, 28, 39):
        src, owner, selected, ids, weights, h = trace[i]
        print('layer', i, 'main', src, 'selector', owner, selected[-1].tolist(),
              'experts', ids[-1].tolist(), 'weights', [round(float(f), 4) for f in weights[-1]])

    # Two entries for position 8. The global one comes from layer 20.
    for i in (24, 25):
        assert trace[i][2][-1].tolist() == [3, 5, 8]
        prob = trace['read', i][0]
        print('layer', i, 'head 0, local 6-9, global 3/5/8, sink',
              *['%.5f' % x for x in prob], 'global mass %.5f' % prob[4:7].sum())
    delta = state.layers[25].window[-2] - state.layers[20].main[8]
    print('position 8 local vs global, max difference %.5f' % delta.abs().max())


if __name__ == '__main__':
    main()
