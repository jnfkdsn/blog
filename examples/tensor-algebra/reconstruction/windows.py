"""Chapter 10. Window rows use None for padding, never a signal index."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Windows:
    n: int
    k: int
    stride: int = 1
    dilation: int = 1
    left: int = 0
    right: int = 0

    def __post_init__(self):
        if min(self.k, self.stride, self.dilation) < 1 or min(self.n, self.left, self.right) < 0:
            raise ValueError("invalid shape or window")

    def indices(self):
        span = 1 + (self.k - 1) * self.dilation
        last = self.n + self.left + self.right - span
        for start in range(0, last + 1, self.stride):
            row = [start + r*self.dilation - self.left for r in range(self.k)]
            yield [i if 0 <= i < self.n else None for i in row]

    def unfold(self, x, pad=0):
        if len(x) != self.n:
            raise ValueError("signal length")
        return [[pad if i is None else x[i] for i in row] for row in self.indices()]

    def fold(self, rows):
        out = [0] * self.n
        for indices, row in zip(self.indices(), rows, strict=True):
            for i, value in zip(indices, row, strict=True):
                if i is not None:
                    out[i] += value
        return out

    def apply(self, x, w, pad=0):
        if len(w) != self.k:
            raise ValueError("kernel length")
        return [sum(t * v for t, v in zip(row, w)) for row in self.unfold(x, pad)]

    def transpose(self, v, w):
        if len(w) != self.k:
            raise ValueError("kernel length")
        return self.fold([[u * coeff for coeff in w] for u in v])


def demo():
    x = [1, 2, 4, 8, 16]
    for plan in (Windows(5, 3), Windows(5, 2, 2, 2), Windows(5, 3, 2, 1, 1, 1),
                 Windows(5, 3, dilation=3)):
        counts = plan.fold(plan.unfold([1]*5))
        print("indices", list(plan.indices()), "counts", counts, "fold(unfold(x))",
              plan.fold(plan.unfold(x)))
    plan = Windows(5, 3, 2)
    v = [[1, 2, 3], [10, 20, 30]]
    print("windows", plan.unfold(x), "fold(v)", plan.fold(v))
    print("unfold(fold(v))", plan.unfold(plan.fold(v)))
    for p in (0, 1):
        for q in (0, 1):
            spec = Windows(5 - 2*p + q, 3, 2, 1, p, p)
            print("padding", p, "remainder", q, "transpose",
                  spec.transpose([4, -1], [2, -1, 3]))
    x, w = [1, 2, 3, 4, 5], [2, -1, 3]
    for pad in (0, 5):
        spec = Windows(5, 3, 2, left=1)
        for a, b in ((1, 1), (2, 1), (1, 2), (2, 2)):
            print("left fill", pad, "scales", a, b,
                  spec.apply([a*t for t in x], [b*t for t in w], pad))


if __name__ == "__main__":
    demo()
