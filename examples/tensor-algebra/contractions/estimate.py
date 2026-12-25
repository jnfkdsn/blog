"""Structural cost of sparse products. Entries here are positive integers."""
from collections import Counter, defaultdict


def multiply(a, b):
    """Dictionary keys are stored coordinates. Count one product per match."""
    rows = defaultdict(list)
    for (j, k), value in b.items():
        rows[j].append((k, value))
    out = defaultdict(int)
    products = 0
    for (i, j), value in a.items():
        for k, other in rows.get(j, ()):
            products += 1
            out[i, k] += value*other
    return dict(out), products


def counts(a, b):
    cols = Counter(j for _, j in a)
    rows = Counter(j for j, _ in b)
    matches = sum(m*rows[j] for j, m in cols.items())
    bound = min(len(a)*max(rows.values(), default=0),
                len(b)*max(cols.values(), default=0))
    return matches, bound


def example(n, swap):
    # A is n by 2, B is 2 by n, C is n by n.
    a = {(i, 0): 1 for i in range(n)}
    a[0, 1] = 1
    j = int(swap)
    b = {(j, k): 1 for k in range(n)}
    b[1-j, 0] = 1
    c = {(k, l): 1+k+l for k in range(n) for l in range(n)}
    return a, b, c


if __name__ == '__main__':
    for swap in (False, True):
        a, b, c = example(4, swap)
        ab, p = multiply(a, b)
        bc, q = multiply(b, c)
        left, r = multiply(ab, c)
        right, s = multiply(a, bc)
        matches, bound = counts(a, b)
        assert matches == p <= bound and left == right
        print('swap', swap, 'inputs', len(a), len(b), len(c))
        print('AB: bound', bound, 'products', p, 'entries', len(ab))
        print('BC: products', q, 'entries', len(bc))
        print('(AB)C', p, '+', r, '=', p+r, 'A(BC)', q, '+', s, '=', q+s)
