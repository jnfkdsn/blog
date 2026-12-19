"""Optimize consecutive layer groups. A cut is the number of completed layers."""

from itertools import combinations
from math import inf

DELTA = (1, 1, 2, 4, 0.5, 0.5)


def solve(costs, groups, cap=None, forbidden=(), brute=False):
    """The six-layer timing example. Each round has a 2 ms decode baseline."""
    return partition(len(costs), groups, lambda g, k, j: 2 + sum(costs[k:j]),
                     cap, forbidden, brute)


def partition(n, groups, cost, cap=None, forbidden=(), brute=False):
    """cost(g,k,j) prices layers [k,j) in round g (starting at 1).

    Minimize maximum cost or, given a cap per round, minimize the sum.
    The caller must check for infinity before using the cuts.
    """
    if not 1 <= groups <= n:
        raise ValueError(groups)

    def time(g, k, j):
        t = cost(g, k, j)
        if (j < n and j in forbidden) or (cap is not None and t > cap):
            return inf
        return t

    if brute:

        def value(cuts):
            t = [time(g, a, b) for g, (a, b) in
                 enumerate(zip((0,) + cuts, cuts + (n,)), 1)]
            return max(t) if cap is None else sum(t)

        return min((value(c), c + (n,)) for c in combinations(range(1, n), groups - 1))
    d = {0: (0, ())}
    for g in range(1, groups + 1):
        d = {
            j: min(
                (max(v, time(g, k, j)) if cap is None else v + time(g, k, j), prev + (j,))
                for k, (v, prev) in d.items()
                if k < j
            )
            for j in range(g, n + 1)
        }
    return d[n]


if __name__ == "__main__":
    for f in ((), (3,)):
        for cap in (None, 6, 7):
            for groups in range(1, len(DELTA) + 1):
                best, cuts = solve(DELTA, groups, cap, f)
                assert best == solve(DELTA, groups, cap, f, True)[0]
                if best < inf:
                    print(
                        "excluded",
                        f,
                        "cap",
                        cap,
                        "groups",
                        groups,
                        "best",
                        best,
                        "ends",
                        cuts,
                    )
