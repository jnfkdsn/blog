"""A second program, independent of the max example. Standard library only."""
from fractions import Fraction
from itertools import product
from struct import pack, unpack


def difference(x):
    return [b - a for a, b in zip(x, x[1:])]


def summary(xs):
    return sum(xs), len(xs)


def merge(left, right):
    return left[0] + right[0], left[1] + right[1]


def mean(pair):
    total, count = pair
    if not count:
        raise ValueError("no mean for an empty sequence")
    return Fraction(total, count)


def reference(x):
    d = difference(x)
    m = mean(summary(d))
    return [v - m for v in d]


def write_back(x, reverse):
    # Read the endpoints before writing. The values stored may be fractions.
    x = list(x)
    n = len(x) - 1
    m = Fraction(x[-1] - x[0], n)
    for j in (range(n - 1, -1, -1) if reverse else range(n)):
        x[j + 1] = x[j + 1] - x[j] - m
    return x[1:]


def write_with_carry(x):
    x = list(x)
    m = Fraction(x[-1] - x[0], len(x) - 1)
    old = x[0]
    for j in range(1, len(x)):
        value = x[j]
        x[j] = value - old - m
        old = value
    return x[1:]


def f32(v):
    """One binary32 rounding for this concrete example, using Python's struct."""
    return unpack("f", pack("f", v))[0]


def rounded_example():
    x = [0., 2.**24, -1., 0.]
    d = [f32(v) for v in difference(x)]
    total = f32(0)
    for v in d:
        total = f32(total + v)
    direct = f32(x[-1] - x[0])
    assert (total, direct) == (1., 0.)
    print("f32 differences", d, "sequential sum", total, "endpoint difference", direct)
    by_terms = f32(d[-1] - f32(total / len(d)))
    by_ends = f32(d[-1] - f32(direct / len(d)))
    assert by_terms != by_ends
    print("last result: by terms", by_terms, "by endpoints", by_ends)


def main():
    x = [5, 1, 7, 2]
    d = difference(x)
    print("X", x, "D", d, "expected", list(map(str, reference(x))))
    other = difference([5, 6, 1, -4])
    for data, split, answer in ((d, 2, -1), (other, 1, -3)):
        left, right = summary(data[:split]), summary(data[split:])
        assert (mean(left), mean(right), len(data)) == (1, -5, 3)
        assert mean(merge(left, right)) == answer
        print("states", left, right, "local means", mean(left), mean(right),
              "global mean", mean(merge(left, right)))
    assert merge((0, 0), summary(d)) == summary(d)
    print("write forward", list(map(str, write_back(x, False))))
    print("write backward", list(map(str, write_back(x, True))))
    tested, mismatches, cuts = 0, 0, 0
    for row in product(range(-2, 3), repeat=4):
        tested += 1
        expected = reference(row)
        assert write_back(row, True) == expected
        assert write_with_carry(row) == expected
        mismatches += write_back(row, False) != expected
        for i in range(4):
            # The two pieces of the input share x[i]; the differences are disjoint.
            combined = merge(summary(difference(row[:i + 1])), summary(difference(row[i:])))
            assert combined == (row[-1] - row[0], len(row) - 1)
            cuts += 1
    print("rows", tested, "forward errors", mismatches, "backward errors 0",
          "carry errors 0", "splits", cuts)
    rounded_example()


if __name__ == "__main__":
    main()
