"""Chapter 16. A pure-Python model of the input domain and two dispatch tables."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "storage"))
from views import View, window


def matrices():
    data = [p % 13 - 6 for p in range(51)]
    packed = View(data, 3, 17, 0, 17, 1)
    column = View([packed.read(i, j) for j in range(17) for i in range(3)], 3, 17, 0, 1, 3)
    return packed, column


def scores(x):
    numbers = [[x.read(i, j) for j in range(x.n)] for i in range(x.m)]
    return [[v - max(row) for v in row] for row in numbers]


def split(k, left_step=1, right_step=1):
    # Offset one and unused tail cells make a stale in-bounds answer visible.
    def part(start, n, step):
        if step < 0:
            raise ValueError("nonnegative stride required")
        data = [-1] * (2 + 6 * step)
        v = View(data, 1, n, 1, 0, step)
        for i in range(n):
            data[v.index(0, i)] = start + (i if step else 0)
        return v

    if not 0 <= k <= 6:
        raise ValueError("bad boundary")
    return part(10, k, left_step), part(20, 6 - k, right_step)


def select(left, right, start, width):
    if type(start) is not int or type(width) is not int:
        raise TypeError("coordinates must be integers")
    if (
        left.m != 1
        or right.m != 1
        or start < 0
        or width < 0
        or start + width > left.n + right.n
    ):
        raise ValueError("invalid request")
    if width == 0:
        return "empty"
    if start + width <= left.n and (width == 1 or left.col == 1):
        return "left"
    if start >= left.n and (width == 1 or right.col == 1):
        return "right"
    return "general"


def take(left, right, start, width):
    route = select(left, right, start, width)
    if route == "empty":
        return []
    if route == "general":
        return window(left, right, 0, start, width)
    src = left if route == "left" else right
    pos = src.offset + (start if route == "left" else start - left.n) * src.col
    return src.data[pos : pos + width]


def retry(early):
    # Only a toy observable log. Test before publishing, or publish twice.
    deliveries = []
    if early:
        deliveries.append(0)
    # A late miss transfers to an implementation that restarts all outputs.
    deliveries.extend([0, -4, -2])
    return deliveries


if __name__ == "__main__":
    x, f = matrices()
    wrong = View(f.data, 3, 17, 0, 17, 1)
    assert scores(x) == scores(f)
    for a in (x, f, wrong):
        print(
            "steps",
            (a.row, a.col),
            "at (1,2)",
            a.index(1, 2),
            "x",
            a.read(1, 2),
            "y",
            scores(a)[1][2],
        )
    print("check first", retry(False), "check late", retry(True))
    for k, step in [(4, 1), (2, 1), (4, 2), (1, 1), (0, 1), (6, 1)]:
        left, right = split(k, step)
        print("k", k, "left step", step, select(left, right, 1, 3), take(left, right, 1, 3))
        if k == 2:
            # Confine the intentional error to the list with padding.
            print("stale packed left", left.data[2:5])
