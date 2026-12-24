"""Chapters 6–9. Read a fixed table, pull back coefficients, fit noisy data."""
from fractions import Fraction as Q


def dot(x, y):
    return sum(a * b for a, b in zip(x, y, strict=True))


def mv(m, x):
    return [dot(row, x) for row in m]


def basis(n):
    for i in range(n):
        yield [int(i == j) for j in range(n)]


def read(f, x):
    out = []
    for i in f:
        if not 0 <= i < len(x):
            raise IndexError("outside input")
        out.append(x[i])
    return out


def pull(n, f, y):
    coeff = [0] * n
    for i, v in zip(f, y, strict=True):
        if not 0 <= i < n:
            raise IndexError("outside input")
        coeff[i] += v
    return coeff


def fit(n, f, y):
    f = tuple(f)  # Reuse the same group assignment for both sums and counts.
    sums = pull(n, f, y)
    counts = pull(n, f, [1] * len(f))
    return [Q(s, c) if c else Q(0) for s, c in zip(sums, counts, strict=True)]


def solve(g, b):
    """Exact elimination for a nonsingular square Gram matrix."""
    n = len(b)
    if len(g) != n or any(len(row) != n for row in g):
        raise ValueError("expected square matrix")
    rows = [[*map(Q, row), Q(v)] for row, v in zip(g, b)]
    for i in range(n):
        pivot = next((j for j in range(i, n) if rows[j][i]), None)
        if pivot is None:
            raise ValueError("singular")
        rows[i], rows[pivot] = rows[pivot], rows[i]
        rows[i] = [v / rows[i][i] for v in rows[i]]
        for j, row in enumerate(rows):
            if j != i:
                rows[j] = [v - row[i] * u for v, u in zip(row, rows[i])]
    return [row[-1] for row in rows]


def adjoint(f, gv, gw, y):
    # The middle operation acts on coefficients, with no inner product.
    return solve(gv, pull(len(gv), f, mv(gw, y)))


def show(xs):
    return "[" + ", ".join(map(str, xs)) + "]"


def demo():
    f = [2, 0, 2]
    print("columns", [read(f, x) for x in basis(3)])
    for y in ([7, 5, 7], [7, 5, 8]):
        print("record", y, "last - first", y[2] - y[0],
              "attainable", read(f, fit(3, f, y)) == y)
    print("pull difference", pull(3, f, [-1, 0, 1]))
    y = [4, 5, 6]
    print("pull", y, "->", pull(3, f, y))
    eye = list(basis(3))
    metrics = {
        "standard": eye,
        "double": [[1, 0, 0], [0, 1, 0], [0, 0, 2]],
        "triple": [[1, 0, 0], [0, 1, 0], [0, 0, 3]],
        "coupled": [[1, 1, 0], [1, 2, 0], [0, 0, 1]],
    }
    for name, gv in metrics.items():
        z = adjoint(f, gv, eye, y)
        for x in basis(3):
            for v in basis(3):
                assert dot(read(f, x), v) == dot(x, mv(gv, adjoint(f, gv, eye, v)))
        print(name, "representative", show(z), "coefficients", show(mv(gv, z)))
    x = fit(3, f, y)
    py = read(f, x)
    residual = [v - u for v, u in zip(y, py)]
    print("fit", show(x), "read back", show(py), "residual", show(residual))
    print("dot with each column", show([dot(read(f, e), residual) for e in basis(3)]))
    print("fit consistent record", show(fit(3, f, [7, 5, 7])))


if __name__ == "__main__":
    demo()
