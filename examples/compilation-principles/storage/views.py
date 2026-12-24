"""Two-dimensional scalar views. Units: elements. No negative strides."""

from dataclasses import dataclass
from math import gcd


@dataclass(frozen=True)
class View:
    data: list
    m: int
    n: int
    offset: int
    row: int
    col: int

    def __post_init__(self):
        if any(
            type(k) is not int or k < 0
            for k in (self.m, self.n, self.offset, self.row, self.col)
        ):
            raise ValueError("expected nonnegative integers")
        if self.m and self.n:
            last = self.offset + (self.m - 1) * self.row + (self.n - 1) * self.col
            if last >= len(self.data):
                raise ValueError("view exceeds its storage")

    def index(self, i, j):
        if type(i) is not int or type(j) is not int:
            raise TypeError("indices must be integers")
        if not (0 <= i < self.m and 0 <= j < self.n):
            raise IndexError((i, j))
        return self.offset + i * self.row + j * self.col

    def read(self, i, j):
        return self.data[self.index(i, j)]

    def transpose(self):
        return View(self.data, self.n, self.m, self.offset, self.col, self.row)

    def cut(self, rows, cols):
        def axis(s, length):
            start, stop, step = s.indices(length)
            if step <= 0:
                raise ValueError("positive slice step required")
            return start, len(range(start, stop, step)), step

        i, m, r = axis(rows, self.m)
        j, n, c = axis(cols, self.n)
        return View(
            self.data,
            m,
            n,
            self.offset + i * self.row + j * self.col,
            r * self.row,
            c * self.col,
        )

    def indices(self):
        return [self.index(i, j) for i in range(self.m) for j in range(self.n)]

    def compact(self):
        return (
            not self.m
            or not self.n
            or ((self.n == 1 or self.col == 1) and (self.m == 1 or self.row == self.n))
        )

    def injective(self):
        if self.m * self.n <= 1:
            return True
        if self.row == self.col == 0:
            return False
        g = gcd(self.row, self.col)
        return self.m <= self.col // g or self.n <= self.row // g


def shared_positions(a, b):
    if a.data is not b.data:
        return set()
    return set(a.indices()).intersection(b.indices())


def window(left, right, i, start, width):
    """Consume a logical concatenation without materializing its full row."""
    if any(type(k) is not int for k in (i, start, width)):
        raise TypeError("indices and width must be integers")
    if (
        left.m != right.m
        or not 0 <= i < left.m
        or min(start, width) < 0
        or start + width > left.n + right.n
    ):
        raise ValueError("invalid window")
    return [
        left.read(i, j) if j < left.n else right.read(i, j - left.n)
        for j in range(start, start + width)
    ]


if __name__ == "__main__":
    base = View(list(range(24)), 4, 6, 0, 6, 1)
    a = base.cut(slice(None), slice(1, None, 2))
    b = base.cut(slice(1, None, 2), slice(1, 5)).transpose()
    for v in (a, b):
        print("view", (v.m, v.n), v.offset, (v.row, v.col), v.indices())
    print("shared", sorted(shared_positions(a, b)))
    copy = [a.data[k] for k in a.indices()]
    b.data[b.index(2, 1)] = 99
    print("A[3,1]", a.read(3, 1), "copy[3,1]", copy[3 * 3 + 1])
    for r, c in [(3, 2), (4, 1), (0, 1)]:
        v = View(base.data, 3, 4, 0, r, c)
        print("strides", (r, c), "injective", v.injective(), "compact", v.compact())
    for k in (0, 2, 4, 6):
        left = View(list(range(10, 10 + k)), 1, k, 0, k, 1)
        right = View(list(range(20, 26 - k)), 1, 6 - k, 0, 6 - k, 1)
        print("split", k, "columns [1,4)", window(left, right, 0, 1, 3))
