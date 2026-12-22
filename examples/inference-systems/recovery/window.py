"""Chapter 24. Trace structural dependencies; evaluate an integer mixer exactly.

Positions start at one. h[l,i] is the output of l layers; KV[l,i] is projected
from h[l-1,i]. This mixer uses the identity projection and sums visible values.
The residual path is essential when two layers share one KV source.
"""
from functools import cache


def evaluate(xs, windows, sources, targets, kept=None):
    visited, hits, kept = {}, set(), kept or {}

    @cache
    def visit(kind, layer, i):
        name = (kind, layer, i)
        if name in kept:
            hits.add(name)
            return kept[name]
        if kind == 'kv':
            y = visit('h', layer - 1, i)
        elif layer == 0:
            y = xs[i - 1]
        else:
            width, src = windows[layer - 1], sources[layer - 1]
            assert 1 <= src <= layer
            begin = max(1, i + 1 - width) if width else 1
            y = visit('h', layer - 1, i)
            y += sum(visit('kv', src, j) for j in range(begin, i + 1))
        visited[name] = y
        return y

    result = tuple(visit(*t) for t in targets)
    return result, visited, hits


def need_after(t, windows, sources):
    # A shared source must satisfy the union of its consumers.
    return sorted({('kv', src, j)
                   for w, src in zip(windows, sources)
                   for j in range(max(1, t - w + 2) if w else 1, t + 1)})


def ready(rows, t, width):
    return all(j in rows for j in range(max(1, t - width + 2), t + 1))


def demo():
    xs = tuple(range(1, 8))
    for name, windows, sources, saved in [
        ('local', (3, 3), (1, 2), []),
        ('one', (3, 3), (1, 2), [('kv', 2, 4)]),
        ('two', (3, 3), (1, 2), [('kv', 2, 4), ('kv', 2, 5)]),
        ('shared', (3, 3), (1, 1), []),
        ('global', (3, None), (1, 2), []),
    ]:
        top = [('h', 2, 6)]
        tail = need_after(6, windows, sources)
        whole, values, _ = evaluate(xs, windows, sources, top + tail)
        kept = {p: values[p] for p in saved}
        for label, targets, ref in [('output', top, whole[:1]), ('resume', tail, whole[1:])]:
            ans, calc, hits = evaluate(xs, windows, sources, targets, kept)
            assert ans == ref
            inputs = sorted(j for k, l, j in calc if (k, l) == ('h', 0))
            print(name, label, 'inputs', inputs, 'hits', sorted(hits), 'values', ans)
            if label == 'resume':
                # Supply only row 7 plus the reconstructed state and consume it.
                step = [('h', 2, 7)]
                y, work, _ = evaluate(xs, windows, sources, step, dict(zip(tail, ans)))
                assert {j for k, l, j in work if l == 0} == {7}
                assert y == evaluate(xs, windows, sources, step)[0]
    # Same position number, wrong prefix.
    k = ('kv', 2, 4)
    old = evaluate(xs, (3, 3), (1, 2), [k])[0][0]
    changed = (1, 12) + xs[2:]
    correct = evaluate(changed, (3, 3), (1, 2), top)[0]
    wrong = evaluate(changed, (3, 3), (1, 2), top, {k: old})[0]
    assert wrong != correct
    print('stale', wrong, 'expected', correct)
    rows = {1, 2, 3, 6, 7, 8, 9}
    print('ready', [t for t in range(11) if ready(rows, t, 3)])


if __name__ == '__main__':
    demo()
