"""Fixed cost for a mixed interval of layers. Times in ms, cuts numbered from one."""

from itertools import combinations
from math import inf

DELTA = (1, 1, 2, 4, 0.5, 0.5)


def solve(costs, groups, cap=None, forbidden=(), brute=False):
    """Minimize maximum duration or, given a gap cap, minimize sum."""
    n = len(costs)
    if not 1 <= groups <= n:
        raise ValueError(groups)

    def time(k, j):
        t = 2 + sum(costs[k:j])
        if (j < n and j in forbidden) or (cap is not None and t > cap):
            return inf
        return t

    if brute:

        def value(cuts):
            t = [time(a, b) for a, b in zip((0,) + cuts, cuts + (n,))]
            return max(t) if cap is None else sum(t)

        return min((value(c), c + (n,)) for c in combinations(range(1, n), groups - 1))
    d = {0: (0, ())}
    for g in range(1, groups + 1):
        d = {
            j: min(
                (max(v, time(k, j)) if cap is None else v + time(k, j), prev + (j,))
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
