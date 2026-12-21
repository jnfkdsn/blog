"""Cross a group boundary, fork, deliberately transplant a different branch's state."""
from copy import deepcopy
import torch
from ced import Prefix, SOURCES
from generate import fitted, tv


def check(p, q):
    assert p.length == q.length and p.recent == q.recent
    for a, b in zip(p.layers, q.layers):
        for field in ('window', 'main', 'key', 'partial'):
            torch.testing.assert_close(getattr(a, field), getattr(b, field),
                                       rtol=1e-9, atol=1e-10)


def main():
    torch.set_num_threads(1)
    m = fitted()
    parent = '始下雨了下雪了大'
    _, root = m.forward(parent)
    _, left = m.forward('雨', deepcopy(root))
    _, right = m.forward('雪', deepcopy(root))
    before = deepcopy(right)
    print('length', right.length, 'main rows', [len(right.layers[i].main) for i in SOURCES])
    for token, branch in [('雨', left), ('雪', right)]:
        path = deepcopy(branch)
        for j, c in enumerate('天了'):
            y, path = m.forward(c, path)
            full, expected = m.forward(parent + token + '天了'[:j+1])
            torch.testing.assert_close(y[-1], full[-1])
            check(path, expected)
        print('branch', token, 'both appends match full logits and state')
    t1, t2 = {}, {}
    target, correct = m.forward('天', deepcopy(right), trace=t1)
    future, _ = m.forward('了', deepcopy(correct), trace=t2)
    for field in ['partial', 'gate', 'index', 'window', 'recent']:
        bad = deepcopy(right)
        if field == 'partial':
            bad.layers[14].partial = left.layers[14].partial
        if field == 'gate':
            bad.layers[14].partial = (bad.layers[14].partial[0], left.layers[14].partial[1])
        if field == 'index':
            bad.layers[20].key = left.layers[20].key
        if field == 'window':
            bad.layers[25].window = left.layers[25].window
        if field == 'recent':
            bad.recent = left.recent
        a, b = {}, {}
        out, bad = m.forward('天', bad, trace=a)
        err = float((bad.layers[14].main[-1] - correct.layers[14].main[-1]).abs().max())
        later, _ = m.forward('了', bad, trace=b)
        print('%7s   source14 max %.7f   TV after 天 %.8f   after 了 %.8f' %
              (field, err, tv(out, target), tv(later, future)))
        if field in ('partial', 'gate'):
            print('  selected at layer 14', a[14][2][-1].tolist(), b[14][2][-1].tolist())
            for base, trial in [(t1, a), (t2, b)]:
                torch.testing.assert_close(base[14][2], trial[14][2])
            assert 4 not in a[14][2][-1] and 4 in b[14][2][-1]
            assert err > 1e-5 and tv(out, target) < 1e-10 and tv(later, future) > 1e-7
    check(before, right)
    check(m.forward(parent)[1], root)
    # Restart from the older exact snapshot. Then compare with an empty-state replay.
    _, restored = m.forward('雪', deepcopy(root))
    check(restored, right)
    state = Prefix()
    for c in parent + '雪':
        _, state = m.forward(c, state)
    check(restored, state)
    print('replay from the fork or from empty: same prefix')


if __name__ == '__main__':
    main()
