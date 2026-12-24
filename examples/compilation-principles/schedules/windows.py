"""Materialize a producer per output tile, then keep just the overlap."""
from tiles import blocks


def windows(x, width=1, *, carry=False):
    """p[j] = x[j]**2. Return adjacent sums and actual calls, by tile."""
    if not x:
        raise ValueError("need at least one input")
    y, calls = [], []
    last = None
    for group in blocks(len(x)-1, width):
        calls.append([])

        def p(j):
            calls[-1].append(j)
            return x[j] ** 2

        if carry:
            if last is None:
                last = p(group.start)
            for j in group:
                right = p(j+1)
                y.append(last+right)
                last = right
        else:
            local = [p(j) for j in range(group.start, group.stop+1)]
            y.extend(left+right for left, right in zip(local, local[1:]))
    return y, calls


if __name__ == "__main__":
    for width, carry in [(1, False), (2, False), (5, False), (2, True)]:
        y, calls = windows([1, 2, 3, 4, 5, 6], width, carry=carry)
        assert y == [5, 13, 25, 41, 61]
        print("width", width, "carry", carry, "evaluations", sum(map(len, calls)), calls)
