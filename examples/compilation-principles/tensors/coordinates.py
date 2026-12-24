"""Coordinate semantics for small tables of integers. No array package is needed."""
from itertools import product

X = ((2, 0, 1, 4), (0, 3, 0, 1))
BIAS = (1, -1, 1, 0)


def coords(shape):
    if any(type(n) is not int or n < 0 for n in shape):
        raise ValueError("nonnegative integer extents required")
    return product(*(range(n) for n in shape))


def winner(a, b):
    """Merge summaries (score, original column); None means no candidate."""
    if a is None:
        return b
    if b is None:
        return a
    return max(a, b, key=lambda p: (p[0], -p[1]))


def summarize(row, indices):
    best = None
    for j in indices:
        best = winner(best, (row[j], j))
    return best


def explain(x, b, i, j):
    if not 0 <= i < len(x) or not 0 <= j < len(b) or len(x[i]) != len(b):
        raise ValueError("expected a valid coordinate and matching widths")
    row = tuple(x[i][k] + b[k] for k in range(len(b)))
    best = summarize(row, range(len(row)))
    return (i, j), [(i, k) for k in range(len(row))], row[j], best, row[j] - best[0]


def center(x, b):
    if not b or any(len(row) != len(b) for row in x):
        raise ValueError("expected one bias per column and positive width")
    y = []
    for row in x:
        t = [v + c for v, c in zip(row, b)]
        m = max(t)
        y.append([a - m for a in t])
    return y


if __name__ == "__main__":
    for shape in ((), (1,), (0,), (2, 0), (0, 2)):
        print("shape", shape, "coordinates", list(coords(shape)))
    print("left, reduction, value, (max, index), difference")
    print(explain(X, BIAS, 0, 0))
    print("center", center(X, BIAS))
    print("transposed t[3, 0] =", X[0][3] + BIAS[3])
    row = (4, 8, 8, 5)
    even, odd = (summarize(row, range(start, len(row), 2)) for start in (0, 1))
    print("even", even, "odd", odd, "merged", winner(even, odd))
    print("empty block", summarize(row, ()))
