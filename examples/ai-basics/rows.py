"""Exact-integer checks for the row example. Python standard library only."""
from itertools import product


def reference(x, b):
    """Nonempty rows. b is shared across rows, one bias per column."""
    if not b or any(len(row) != len(b) for row in x):
        raise ValueError("expect a positive, common width")
    t = [[a + bias for a, bias in zip(row, b)] for row in x]
    maxima = [max(row) for row in t]
    y = [[a - m for a in row] for row, m in zip(t, maxima)]
    return t, maxima, y


def blocked(row, width):
    """Combine maxima of the nonempty pieces, then broadcast once."""
    if not row or width <= 0:
        raise ValueError("a maximum needs a nonempty row and a positive tile width")
    partial = [max(row[j:j + width]) for j in range(0, len(row), width)]
    m = max(partial)
    return partial, [v - m for v in row]


def premature(row):
    m = row[0]
    y = []
    for v in row:
        m = max(m, v)
        y.append(v - m)
    return y


def main():
    x = [[-6, 0, -6], [2, 3, -1]]
    b = [1, -2, 2]
    t, maxima, y = reference(x, b)
    print("T", t, "M", maxima, "Y", y)
    assert y == [[-3, 0, -2], [0, -2, -2]]
    for row, answer in zip(t, y):
        partial, out = blocked(row, 2)
        assert out == answer
        print("partial maxima", partial, "premature", premature(row), "expected", answer)

    # A square hides the shape error when rank-one maxima align to the last axis.
    square, m, correct = reference([[-5, -2], [3, 1]], [0, 0])
    wrong = [[v - m[j] for j, v in enumerate(row)] for row in square]
    assert wrong == [[-3, -5], [5, -2]] and correct == [[-3, 0], [0, -2]]
    print("square", "align-last", wrong, "align-rows", correct)

    # Read the same matrix from two distinct physical layouts.
    for sr, sc in ((3, 1), (1, 2)):
        data = [None] * 6
        for i, j in product(range(2), range(3)):
            data[sr*i + sc*j] = x[i][j]
        offsets = [sr*i for i in range(2)]
        assert [data[p] for p in offsets] == [-6, 2]
        print("stride", (sr, sc), "storage", data, "column zero", offsets)
    bad_x = [data[:3], data[3:]]  # Treat the second layout as the first.
    bad_y = reference(bad_x, b)[2]
    assert bad_y[0] == [-7, -2, 0] and bad_y != y
    print("wrong stride", bad_y)

    # A shifted write can destroy a later read, despite distinct output indices.
    for offset, reverse in product((0, 1), (False, True)):
        u = [4, -1, 3, 2]
        for p in (range(2, -1, -1) if reverse else range(3)):
            u[p + offset] = u[p] + u[p + 1]
        z = u[offset:offset + 3]
        assert (z == [3, 2, 5]) == (offset == int(reverse))
        print("destination offset", offset, "reverse", reverse, "result", z)

    for row, width in (([], 4), ([0], 0)):
        try:
            blocked(row, width)
        except ValueError:
            pass
        else:
            raise AssertionError("expected a rejected input")
    assert reference([], [1, 2, 3]) == ([], [], [])
    assert blocked(list(range(-12, 1)), 4)[0] == [-9, -5, -1, 0]

    checks = mismatches = 0
    for n in range(1, 7):
        for row in product(range(-2, 3), repeat=n):
            expected = reference([list(row)], [0] * n)[2][0]
            for width in (1, 2, 3, 4, 8):
                assert blocked(row, width)[1] == expected
                checks += 1
            # An early write succeeds exactly when the first value is a maximum.
            differs = premature(row) != expected
            assert differs == (row[0] < max(row))
            mismatches += differs
    print("blocked checks", checks, "rows", checks // 5, "premature mismatches", mismatches)


if __name__ == "__main__":
    main()
