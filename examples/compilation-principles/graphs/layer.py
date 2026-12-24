"""A fixed family of tensor programs. Python 3.10+, no packages."""
from collections.abc import Callable
from dataclasses import dataclass

A = [[1, -2, 3], [0, 1, -1]]
B = [[1, -2, 3], [0, 1,  1]]
C = [[1, -2, 3], [1, 1, -2]]
W = [[1, 0], [2, -1], [1, 2]]
BIAS = [0.5, -0.5]


def reference(x, w, b):
    """Mathematical specification, building the entire table before ReLU."""
    columns = list(zip(*w, strict=True))
    t = [[sum(a * c for a, c in zip(row, col, strict=True)) + bias
          for col, bias in zip(columns, b, strict=True)] for row in x]
    return t, [[max(0, v) for v in row] for row in t]


def emit(m, k, n, both):
    # Interpolate only checked, positive built-in integers. No program text input.
    if not all(type(d) is int and d > 0 for d in (m, k, n)) or type(both) is not bool:
        raise ValueError("expected three positive dimensions and a boolean")
    lines = [
        "def compute(x, w, b, y" + (", t" if both else "") + "):",
        f"    for i in range({m}):",
        f"        for j in range({n}):",
        "            s = 0",
        f"            for r in range({k}):",
        "                s += x[i][r] * w[r][j]",
        "            v = s + b[j]",
    ]
    if both:
        lines.append("            t[i][j] = v")
    lines.append("            y[i][j] = max(0, v)")
    return "\n".join(lines) + "\n"


def shape(a, rows, cols):
    return len(a) == rows and all(len(row) == cols for row in a)


@dataclass
class Program:
    m: int
    k: int
    n: int
    both: bool
    source: str
    compute: Callable
    calls: int = 0

    def __call__(self, x, w, b):
        if not (shape(x, self.m, self.k) and shape(w, self.k, self.n) and len(b) == self.n):
            raise ValueError("input shape does not match this program")
        y = [[None] * self.n for _ in range(self.m)]
        self.calls += 1
        if self.both:
            t = [[None] * self.n for _ in range(self.m)]
            self.compute(x, w, b, y, t)
            return t, y
        self.compute(x, w, b, y)
        return y


def build(m, k, n, both=False):
    source = emit(m, k, n, both)
    code = compile(source, "<layer>", "exec")
    names = {}
    exec(code, names)
    return Program(m, k, n, both, source, names["compute"])


if __name__ == "__main__":
    run = build(2, 3, 2)
    print(run.source)
    ya = run(A, W, BIAS)
    yb = run(B, W, BIAS)
    print("A", ya)
    print("B", yb)
    print("same program, calls", run.calls)
    assert ya == reference(A, W, BIAS)[1] and yb == reference(B, W, BIAS)[1]
    assert run.calls == 2
    pair = build(2, 3, 2, both=True)
    print(pair.source)
    ta, ya = pair(A, W, BIAS)
    tc, yc = pair(C, W, BIAS)
    print("A", ta, ya)
    print("C", tc, yc)
    assert ya == yc and ta != tc
    assert (ta, ya) == reference(A, W, BIAS) and (tc, yc) == reference(C, W, BIAS)
