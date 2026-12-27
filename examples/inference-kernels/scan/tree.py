"""Ordered, inclusive affine scan from an exclusive up/down tree. Standard library only."""

from itertools import accumulate

ID = (1, 0)


def join(left, right):
    a, b = left
    c, d = right
    return c * a, c * b + d


def apply(pair, h):
    a, b = pair
    return a * h + b


def exclusive(data):
    if not data:
        return []
    n = 1 << (len(data) - 1).bit_length()
    nodes = [ID] * n + data + [ID] * (n - len(data))
    for i in reversed(range(1, n)):
        nodes[i] = join(nodes[2 * i], nodes[2 * i + 1])
    nodes[1] = ID
    for i in range(1, n):
        before, left = nodes[i], nodes[2 * i]
        nodes[2 * i] = before
        nodes[2 * i + 1] = join(before, left)
    return nodes[n : n + len(data)]


def reset(data, initials):
    # The segment start still consumes its input.
    return [(0, apply(f, initials[i])) if i in initials else f for i, f in enumerate(data)]


def check(data, initials):
    pairs = reset(data, initials)
    before = exclusive(pairs)
    after = [join(p, f) for p, f in zip(before, pairs)]
    assert after == list(accumulate(pairs, join))
    h = 0
    for i, f in enumerate(data):
        h = apply(f, initials.get(i, h))
        assert after[i] == (0, h)
    return [v for a, v in after]


if __name__ == "__main__":
    rows = [(2, 1), (3, 4), (1, -2), (2, 0), (-1, 1), (2, 2), (1, 3), (2, -1)]
    for n in range(9):
        check(rows[:n], {0: 2, 3: 5, 4: 1, 7: 3})
    for start in (3, 4, 5):
        init = {0: 2, start: 5}
        print("cut", start, "encoded", reset(rows, init), "outputs", check(rows, init))
    print("prefix before row 3", exclusive(rows)[3])
