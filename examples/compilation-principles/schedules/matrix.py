"""A finite family of lowerings for t = A @ W + b. Integer arithmetic."""
from itertools import accumulate


def sizes(m, k, n):
    if not all(type(x) is int for x in (m, k, n)) or m < 0 or k < 0 or n < 1:
        raise ValueError("M,K >= 0 and N >= 1 must be integers")


def example(m=3, k=7, n=17):
    sizes(m, k, n)
    def table(h, w):
        return [[(i*w+j) % 13 - 6 for j in range(w)] for i in range(h)]
    return table(m, k), table(k, n), [(j*3) % 11 - 5 for j in range(n)]


def reference(a, w, b):
    """Independent pointwise definition. b gives the width even when K=0."""
    return [[sum(x * weights[j] for x, weights in zip(row, w, strict=True)) + bias
             for j, bias in enumerate(b)] for row in a]


def emit(m, k, n, width=None):
    """Only integer loop parameters are inserted. Input values arrive at run time."""
    sizes(m, k, n)
    prologue = f"""def kernel(A, W, b):
    t = [[None] * {n} for _ in range({m})]
    for i in range({m}):
"""
    if width is None:
        body = f"""        for j in range({n}):
            acc = 0
            for r in range({k}):
                acc += A[i][r] * W[r][j]
            t[i][j] = acc + b[j]
"""
    else:
        if type(width) is not int or width < 1:
            raise ValueError("tile width must be a positive integer")
        body = f"""        for lo in range(0, {n}, {width}):
            size = min({width}, {n} - lo)
            acc = [0] * size
            for r in range({k}):
                x = A[i][r]
                for u in range(size):
                    acc[u] += x * W[r][lo + u]
            for u in range(size):
                t[i][lo + u] = acc[u] + b[lo + u]
"""
    return prologue + body + "    return t\n"


def build(m, k, n, width=None):
    namespace = {}
    exec(emit(m, k, n, width), namespace)

    def run(a, w, b):
        if (len(a) != m or len(w) != k or len(b) != n or
                any(len(row) != k for row in a) or any(len(row) != n for row in w)):
            raise ValueError("shape mismatch")
        return namespace["kernel"](a, w, b)
    return run


if __name__ == "__main__":
    A, W, b = example()
    terms = [x * row[16] for x, row in zip(A[0], W)]
    print("terms", terms)
    print("prefix", list(accumulate(terms, initial=0)), "bias", b[16])
    for tile in (None, 16):
        print(emit(3, 7, 17, tile))
        t = build(3, 7, 17, tile)(A, W, b)
        assert t == reference(A, W, b)
        print("t[0]", t[0])
        print("t[0,16]", t[0][16], "max", max(t[0]), "y[0,16]", t[0][16]-max(t[0]))
    print("empty K", build(2, 0, 3, 2)([[], []], [], [5, 6, 7]))
