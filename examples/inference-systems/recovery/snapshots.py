"""Chapter 27. Exact prefix, optional last-step replay, and an integer lower hull."""

from collections import deque
from itertools import accumulate, combinations, product
from random import Random

from functools import lru_cache


def place(freq, count):
    # positions 0..n. A free state at zero, count extra unit-sized snapshots.
    n = len(freq) - 1
    mass = list(accumulate(freq, initial=0))
    weighted = list(accumulate((t*f for t, f in enumerate(freq)), initial=0))
    next_pos = {}

    def interval(i, j):
        return weighted[j] - weighted[i] - i * (mass[j] - mass[i])

    @lru_cache(None)
    def solve(i, left):
        if left == 0:
            return interval(i, n+1)
        best, nxt = min((interval(i, j) + solve(j, left-1), j)
                        for j in range(i+1, n-left+2))
        next_pos[i, left] = nxt
        return best

    best = solve(0, count)
    i = 0
    chosen = []
    for left in range(count, 0, -1):
        i = next_pos[i, left]
        chosen.append(i)
    return best, tuple(chosen)


def replay_cost(freq, selected):
    return sum(f * (t-max(p for p in (0,*selected) if p <= t)) for t,f in enumerate(freq))


def shifted(requests, n):
    """(matched depth t, multiplicity, must replay the last step)."""
    freq = [0] * (n + 1)
    fixed = 0
    for t, weight, last in requests:
        assert 0 <= last <= t <= n and last in (0, 1) and weight >= 0
        freq[t - last] += weight
        fixed += weight * last
    return freq, fixed


def direct(positions, requests):
    # No shifting. A snapshot exactly at t is unusable if the output is missing.
    total = 0
    for t, weight, last in requests:
        start = max((p for p in positions if p < t or (p == t and not last)), default=0)
        total += weight * (t - start)
    return total


def linear(freq, k, trace=False):
    """For each of k layers, insert increasing positions s, query at P[j]."""
    n = len(freq) - 1
    assert 0 <= k <= n and all(f >= 0 for f in freq)
    P = list(accumulate(freq))
    T = list(accumulate(t * f for t, f in enumerate(freq)))
    previous = T[:]
    parents = []
    pushed = popped = 0

    def obsolete(a, b, c):
        # y = intercept - s*x. Intersection(a,b) >= intersection(b,c).
        return (b[1] - a[1]) * (c[0] - b[0]) >= (c[1] - b[1]) * (b[0] - a[0])

    def value(line, x):
        return line[1] - line[0] * x

    for m in range(1, k + 1):
        hull = deque()
        current, parent = [None] * (n + 1), [None] * (n + 1)
        for j in range(m, n + 1):
            candidate = (j, previous[j - 1] - T[j - 1] + j * P[j - 1])
            if trace:
                print("layer", m, "end", j, "insert", candidate, end=" ")
            while len(hull) > 1 and obsolete(hull[-2], hull[-1], candidate):
                if trace:
                    print("pop back", hull[-1][0], end=" ")
                hull.pop()
                popped += 1
            hull.append(candidate)
            pushed += 1
            while len(hull) > 1 and value(hull[1], P[j]) < value(hull[0], P[j]):
                if trace:
                    print("pop front", hull[0][0], end=" ")
                hull.popleft()
                popped += 1
            parent[j] = hull[0][0]
            current[j] = T[j] + value(hull[0], P[j])
            if trace:
                print("P", P[j], "T", T[j], "winner", parent[j], "cost", current[j])
        parents.append(parent)
        previous = current
    j, chosen = n, []
    for parent in reversed(parents):
        s = parent[j]
        chosen.append(s)
        j = s - 1
    assert popped <= pushed == k * n - k * (k - 1) // 2
    return previous[n], tuple(reversed(chosen)), (pushed, popped)


def check(requests, n, k, enumerate_all=True):
    freq, fixed = shifted(requests, n)
    optimal, path = place(freq, k)
    fast, positions, counts = linear(freq, k)
    assert fast == optimal
    for picked in (positions, path):
        assert len(set(picked)) == k and all(1 <= x <= n for x in picked)
        assert direct(picked, requests) == optimal + fixed
    if enumerate_all:
        brute = min(direct(p, requests) for p in combinations(range(1, n + 1), k))
        assert brute == optimal + fixed
    return fast + fixed, positions, counts


def run():
    example = [0, 1, 4, 0, 0, 2, 0, 5, 1]
    print("example", example, linear(example, 2, trace=True), place(example, 2))
    fit, held = [0,0,9,1,0,0,0,0,2], [0,0,0,1,0,0,0,0,11]
    for s in range(1, 9):
        print("position", s, "fit", replay_cost(fit, [s]), "held", replay_cost(held, [s]))
    print("fit/held optimal", place(fit, 1), place(held, 1))
    for a, b, expected in [(0, 0, (3, 8)), (0, 1, (14, 7)), (1, 1, (14, 7))]:
        requests = [(3, 1, a), (8, 11, b)]
        costs = [direct([s], requests) for s in range(1, 9)]
        val, path, _ = check(requests, 8, 1)
        assert (val, path[0]) == expected
        print("last step required", a, b, "costs for s=1..8", costs, "best", val, path)
    small = 0
    for n in range(1, 6):
        # Each depth admits neither, either or both output requirements.
        for flags in product(range(4), repeat=n):
            queries = [
                (i, 1, b) for i, mask in enumerate(flags, 1) for b in range(2) if mask >> b & 1
            ]
            for k in range(n + 1):
                check(queries, n, k)
                small += 1
    assert small == 7736
    rng = Random(27)
    for _ in range(120):
        n = rng.randint(6, 48)
        queries = [(t, rng.choice([0, 1, 3, 10**12]), rng.randrange(2)) for t in range(1, n + 1)]
        check(queries, n, rng.randrange(n + 1), enumerate_all=False)
    print("exhaustive vs shifted DP and hull", small, "weighted cases vs quadratic DP", 120)
    n, k = 4096, 12
    freq = [0] + [rng.randrange(5) for _ in range(n)]
    cost, path, ops = linear(freq, k)
    assert direct(path, [(t, f, 0) for t, f in enumerate(freq)]) == cost
    print("n,k", n, k, "pushes and pops", ops, "objective", cost, "positions", path)


if __name__ == "__main__":
    run()
