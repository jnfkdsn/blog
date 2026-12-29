"""Prefix feasibility on a block grid. The bit at position 0 describes the first page."""

from itertools import product


def present(mask, number):
    return bool(mask & (1 << (number - 1)))


def points(masks, limit, need=2):
    """All complete prefixes, last window pages, and exact state checkpoints."""
    dense, window, state = masks
    ans = [{0}, {0}, {0}]
    for i in range(1, limit + 1):
        if all(present(dense, j) for j in range(1, i + 1)):
            ans[0].add(i)
        if all(present(window, j) for j in range(max(1, i - need + 1), i + 1)):
            ans[1].add(i)
        if present(state, i):
            ans[2].add(i)
    return ans


def count(check=None):
    cases = misses = 0
    for masks in product(range(16), repeat=3):
        sets = points(masks, 4)
        for limit in range(5):
            common = max(i for i in set.intersection(*sets) if i <= limit)
            naive = min(max(i for i in s if i <= limit) for s in sets)
            misses += common != naive
            cases += 1
            if check:
                check(masks, limit, common)
    return {"cases": cases, "min_wrong": misses}


if __name__ == "__main__":
    print(points((31, 27, 10), 5))
    print(count())
