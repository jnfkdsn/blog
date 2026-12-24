"""Finite walks. Directed input, one record per edge, including parallel edges."""
from dataclasses import dataclass
from math import inf
from operator import add, mul, or_, and_
from functools import reduce


@dataclass(frozen=True)
class Semiring:
    name: str
    combine: object
    extend: object
    zero: object
    one: object

    def fold(self, it):
        return reduce(self.combine, it, self.zero)


COUNT = Semiring('count', add, mul, 0, 1)
REACH = Semiring('reach', or_, and_, False, True)
COST = Semiring('min+', min, add, inf, 0)
SCORE = Semiring('max+', max, add, -inf, 0)
SYSTEMS = COUNT, REACH, COST, SCORE
EDGES = [(0, 1, 2), (0, 1, 5), (1, 2, 4), (0, 2, 9), (2, 2, 1), (0, 3, 0), (3, 2, 8)]


def adjacency(s, edges, n):
    a = [[s.zero]*n for _ in range(n)]
    for i, j, v in edges:
        if not (0 <= i < n and 0 <= j < n):
            raise ValueError('vertex outside graph')
        x = s.one if s in (COUNT, REACH) else v
        a[i][j] = s.combine(a[i][j], x)
    return a


def mm(s, a, b):
    r = range(len(a))
    if len(a) != len(b) or any(len(row) != len(a) for t in (a, b) for row in t):
        raise ValueError('equal square matrices only')
    return [[s.fold(s.extend(a[i][j], b[j][k]) for j in r) for k in r] for i in r]


def plus(s, a, b):
    return [[s.combine(x, y) for x, y in zip(u, v, strict=True)] for u, v in zip(a, b, strict=True)]


def power(s, a, k):
    if type(k) is not int or k < 0:
        raise ValueError('nonnegative step count required')
    r = range(len(a))
    p = [[s.one if i == j else s.zero for j in r] for i in r]
    for _ in range(k):
        p = mm(s, p, a)
    return p


def demo():
    for s in SYSTEMS:
        a = adjacency(s, EDGES, 4)
        identity = power(s, a, 0)
        y = power(s, a, 2)
        twice = power(s, adjacency(s, [*EDGES, EDGES[0]], 4), 2)
        upto = plus(s, plus(s, identity, a), y)
        padded = power(s, plus(s, identity, a), 2)
        print(s.name, 'by middle', [s.extend(a[0][j], a[j][2]) for j in range(4)],
              'exact', y[0][2], 'repeat 0->1', twice[0][2],
              'up to', upto[0][2], 'padded', padded[0][2])
    a = adjacency(COST, EDGES, 4)
    fake = [[0 if v == inf else v for v in row] for row in a]
    y, wrong = mm(COST, a, a), mm(COST, fake, fake)
    i, k = next((i, k) for i in range(4) for k in range(4) if y[i][k] != wrong[i][k])
    print('absent as 0, first mismatch', (i, k), y[i][k], 'vs', wrong[i][k])


if __name__ == '__main__':
    demo()
