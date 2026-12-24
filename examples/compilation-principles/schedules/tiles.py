"""Integer block programs and explicit interleavings, not hardware traces."""
from collections import Counter
from itertools import combinations
from struct import pack, unpack

from matrix import example, reference


def blocks(n, width):
    if type(n) is not int or type(width) is not int or n < 0 or width <= 0:
        raise ValueError("nonnegative extent and positive integer width required")
    for q in range((n + width - 1) // width):
        yield range(q * width, min(n, (q + 1) * width))


def tile(row, w, b, columns):
    """One program instance owns all the given columns of a row."""
    acc = [0] * len(columns)
    for r, x in enumerate(row):
        for u, j in enumerate(columns):
            acc[u] += x * w[r][j]
    return [acc[u] + b[j] for u, j in enumerate(columns)]


def phased(row, w, b, width):
    """Three synchronous stages. Each list comprehension finishes before the next stage."""
    groups = list(blocks(len(b), width))
    if not groups:
        raise ValueError("a row maximum needs a column")
    saved = [tile(row, w, b, group) for group in groups]
    partial = [max(t) for t in saved]
    high = max(partial)
    y = [v - high for t in saved for v in t]
    return partial, y


def split(terms, bias, size, *, binary32=False):
    """Compare two addition orders. In binary32 mode round inputs and sums.

    Use finite floats or integers up to 2**53 in magnitude, with no FP32
    overflow. Terms are supplied, so multiplication and FMA are out of scope.
    """
    def f32(x):
        return unpack(">f", pack(">f", x))[0]

    if binary32:
        terms = [f32(x) for x in terms]
        bias = f32(bias)

    def plus(a, b):
        return f32(a + b) if binary32 else a + b

    def fold(seq, start=0):
        value = start
        for x in seq:
            value = plus(value, x)
        return value

    chain, partial = 0, []
    for group in blocks(len(terms), size):
        chunk = [terms[r] for r in group]
        chain = fold(chunk, chain)
        partial.append(fold(chunk))
    return plus(chain, bias), plus(fold(partial), bias), partial


def interleavings(first, second):
    """Each worker reads a total, adds its own contribution, then writes once."""
    for left in combinations(range(4), 2):
        total, pending, trace = 0, {}, []
        for step in range(4):
            worker = "L" if step in left else "R"
            if worker not in pending:
                pending[worker] = total + (first if worker == "L" else second)
                trace.append(worker + ".read=" + str(total))
            else:
                total = pending[worker]
                trace.append(worker + ".write=" + str(total))
        yield trace, total


if __name__ == "__main__":
    a, w, b = example()
    t = reference(a, w, b)
    for width in (16, 8, 4):
        groups = list(blocks(len(b), width))
        partial, y = phased(a[0], w, b, width)
        assert y == [v-max(t[0]) for v in t[0]]
        print("width", width, "sizes", [len(g) for g in groups], "maxima", partial,
              "y[16]", y[16])
    terms = [x*row[16] for x, row in zip(a[0], w)]
    print("exact", split(terms, b[16], 4))
    print("binary32", split([0, 2**24, 1, -(2**24)], 0, 2, binary32=True))
    totals = Counter()
    for actions, final in interleavings(5, -4):
        print(*actions, "sum", final)
        totals[final] += 1
    print("sum frequencies", dict(totals))
    print("negative tail", phased([], [], [-5, -2, -7], 2))
