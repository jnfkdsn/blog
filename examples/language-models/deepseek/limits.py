"""Trace global entries, block candidates and temporary selections separately."""
from math import ceil
import torch
from ced import PUBLISHED as limits, Model, SOURCES, INDEXERS, candidates, choose
from recover import check


def main():
    torch.set_num_threads(1)
    m = Model(limits)
    text = ('始' + '下雨了下雪了大雨天' * 114)[:1024]
    state = None
    for s in [text, '雨', '了']:
        trace = {}
        y, state = m.forward(s, state, trace=trace)
        n = state.length
        sizes = [len(state.layers[j].main) for j in SOURCES]
        print(n, sizes, sum(sizes), 'incomplete', [i for i in SOURCES
              if state.layers[i].partial is not None], 'selections',
              [int((trace[i][2][-1] >= 0).sum()) for i in (14, 20, 24)])
        assert sizes == [n//2]*3 + [n]
        if n > len(text):
            # The first append leaves a live half-group, the second consumes it.
            expected = {}
            z, whole = m.forward((text + '雨了')[:n], trace=expected)
            check(state, whole)
            for i in INDEXERS:
                torch.testing.assert_close(trace[i][2][-1], expected[i][2][-1])
            torch.testing.assert_close(y[-1], z[-1])
            print(n, 'states and last selections match, max logit difference %.2g' %
                  (y[-1] - z[-1]).abs().max())

    # Single-row scores at increasing lengths. No full model run at these lengths.
    for n in (16384, 16385, 16386):
        score = -torch.arange(n, dtype=torch.float64)[None]
        if n == 16386:
            score[0, 16376] = 2.  # a different query wants the first row of block 2047
        mask = candidates(score, torch.tensor([n]), limits)
        rescored = score.clone()
        rescored[0, 16376] = 3.
        selected = choose(rescored.masked_fill(~mask, -torch.inf), limits.top)
        print(n, 'blocks', ceil(n/8), 'eligible rows', int(mask.sum()),
              'excluded', (~mask[0]).nonzero().flatten().tolist(),
              'selected 16376?', bool((selected == 16376).any()))
        assert bool((selected == 16376).any()) == (n != 16385)

    for n in (5, 11):
        score = torch.tensor([[0., 0., 1., -1., 1.] + [-torch.inf] * (n-5)])
        idx = score.topk(3, sorted=False).indices.sort().values
        print('width', n, 'torch.topk', idx[0].tolist(), 'stable', choose(score, 3)[0].tolist())


if __name__ == '__main__':
    main()
