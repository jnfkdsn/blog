"""A hand-indexed loop. Compare with the general specification and two orders."""
from pathlib import Path
from itertools import chain
from labels import table, strict

A = [[1, 2, 3], [0, 1, 1]]
B = [[1, 0], [1, 1], [0, 1]]
W = [2, 3, 5]


def trace(a, b, w, columns, seed, show=False):
    m, n, r = len(a), columns, len(w)
    x = table((m, r), chain.from_iterable(a))
    y = table((r, n), chain.from_iterable(b))
    z = table((r,), w)
    expected = strict('ij,jk,j->ik', x, y, z)
    for order in (strict('ij,jk->ik', strict('ij,j->ij', x, z), y),
                  strict('ij,jk->ik', x, strict('jk,j->jk', y, z))):
        assert order == expected
    result = []
    for i in range(m):
        for k in range(n):
            old = seed
            for j in range(r):
                term = a[i][j] * b[j][k] * w[j]
                if show:
                    print((i, k, j), 'reads', a[i][j], b[j][k], w[j],
                          'acc', old, '+', term, '=', old + term)
                old += term
            assert old == seed + expected[1][i, k]
            result.append(old)
    return result


if __name__ == '__main__':
    values = trace(A, B, W, 2, 10, True)
    print('seeded', values)
    expected = (Path(__file__).parent/'results/expected.txt').read_text().split()
    assert values == list(map(int, expected))
    print('empty j', trace([[], []], [], [], 2, 10))
    for row in [[1, 0], [0, 1]]:
        print(row, 'sum', sum(row), 'weighted', trace([row], [[1], [1]], [2, 3], 1, 0))
