"""Forward shape inference and inverse image of a required result width."""
from itertools import zip_longest


def width(n, p, *, fixed=False):
    if type(n) is not int or type(p) is not int or min(n, p) < 0:
        raise ValueError("invalid extent")
    if p == 1 or p == n:
        return n
    if not fixed and n == 1:
        return p
    raise ValueError(f"incompatible widths {n} and {p}")


def broadcast(left, right):
    axes = zip_longest(reversed(left), reversed(right), fillvalue=1)
    return tuple(reversed([width(n, p) for n, p in axes]))


def sources(h, *, fixed=False):
    """All possible (product width, bias length) pairs, without a search limit."""
    if type(h) is not int or h < 0:
        raise ValueError("invalid extent")
    candidates = {(h, h), (h, 1)}
    if not fixed:
        candidates.add((1, h))
    return sorted(candidates)


def infer(m, k, length, n, p, *, fixed=False):
    if any(type(d) is not int or d < 0 for d in (m, k, length)):
        raise ValueError("invalid extent")
    if k != length:
        raise ValueError("unmatched dot product dimensions")
    h = width(n, p, fixed=fixed)
    if not h:
        raise ValueError("empty reduction axis in score model")
    return {"product": (m, n), "scores": (m, h), "max": (m, 1), "difference": (m, h)}


if __name__ == "__main__":
    print("broadcast", broadcast((2, 1, 4), (3, 1)))
    for h in (0, 1, 8):
        print("width", h, "fixed", sources(h, fixed=True), "both", sources(h))
    for dims in [(2, 3, 3, 1, 8), (2, 3, 3, 0, 1), (0, 3, 3, 8, 1),
                 (2, 0, 0, 8, 8), (2, 3, 2, 8, 8)]:
        try:
            print(dims, infer(*dims))
        except ValueError as exc:
            print(dims, exc)
