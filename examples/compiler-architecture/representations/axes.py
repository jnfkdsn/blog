"""A finite separating test is stronger than trying more equal row means."""
from fractions import Fraction
from itertools import product


def center(x, axis):
    means = [Fraction(sum(row), len(row)) for row in x]
    return [[v - means[axis(i, j)] for j, v in enumerate(row)] for i, row in enumerate(x)]


def row(i, j):
    return i


def column(i, j):
    return j


def main():
    x = [[1, 3], [5, 9]]
    print("row", center(x, row))
    print("column", center(x, column))
    blind = 0
    total = 0
    for a, b, c, d in product(range(4), repeat=4):
        x = [[a, b], [c, d]]
        same = center(x, row) == center(x, column)
        assert same == (a + b == c + d)
        blind += int(same)
        total += 1
    print("same result", blind, "of", total)
    assert blind == 44


if __name__ == "__main__":
    main()
