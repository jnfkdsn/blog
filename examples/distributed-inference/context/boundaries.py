"""Standalone arithmetic for the chapter examples. No timing measurements."""

from argparse import ArgumentParser
from math import ceil
from itertools import accumulate


def stripes(n, c, g):
    q, r = divmod(n, c * g)
    return [q * g + min(max(r - k * g, 0), g) for k in range(c)]


def loc(t, c, g, page):
    cycle, within = divmod(t, c * g)
    owner, tail = divmod(within, g)
    return (owner, *divmod(cycle * g + tail, page))


def inverse(r, j, a, c, g, page):
    cycle, tail = divmod(j * page + a, g)
    return (cycle * c + r) * g + tail


def pairs(prefix, tokens, c, w=None):
    assert tokens % (2 * c) == 0
    block = tokens // (2 * c)
    counts = [min(prefix + i + 1, w) if w else prefix + i + 1 for i in range(tokens)]
    cost = [sum(counts[s : s + block]) for s in range(0, tokens, block)]
    return (
        [cost[2 * i] + cost[2 * i + 1] for i in range(c)],
        [cost[i] + cost[-i - 1] for i in range(c)],
    )


def compose(left, right):
    a, b = left
    u, v = right
    return u * a, u * b + v


def replay(snapshot, raw):
    prev, s = snapshot
    for x in raw:
        s = 2 * s + prev + x
        prev = x
    return prev, s


def mixed():
    xs = [2, 1, 3, 4, 5, 0]
    start = (0, 0)
    steps = [replay(start, xs[:n]) for n in range(len(xs) + 1)]
    transforms = [(2, u + v) for u, v in zip([0] + xs, xs)]
    assert list(accumulate(transforms, compose)) == [
        (2**i, s) for i, (_, s) in enumerate(steps) if i
    ]
    a, b = steps[4], steps[5]
    print("states", steps)
    wrong = replay((b[0], a[1]), xs[5:])
    assert wrong != steps[-1] == replay(a, xs[4:])
    print("mixed, replay", wrong, steps[-1])
    # Identical final state on zero input, distinct action on nonzero input.
    assert compose((1, 3), (2, 1)) != compose((1, 3), (4, 1))


def capacity():
    unit = 28 * 2 * 128 * 4
    live = [27 * 4] * 2
    target = [8 * x for x in stripes(27, 2, 1)]
    sent = [t // 2 for t in reversed(target)]
    pages = [ceil(t / 32) * 32 for t in target]
    print("unit", unit, "sent", sent, "bytes", [m * unit for m in sent])
    for retained in (target, pages):
        print("resident at cut", [a + b for a, b in zip(live, retained)])
    print(
        "paged plus one-layer send and receive",
        [((a + b) * unit + 27 * 4 * (unit // 28)) for a, b in zip(live, pages)],
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--length", type=int, default=27)
    p.add_argument("--stripe", type=int, default=1)
    a = p.parse_args()
    if a.length < 0 or a.stripe <= 0:
        p.error("non-negative length, positive stripe")
    print("local lengths", stripes(a.length, 2, a.stripe))
    print("append (rank, local page, offset)", loc(a.length, 2, a.stripe, 4))
    for prefix, w in [(0, None), (32, None), (0, 5)]:
        print("pairs", prefix, w, pairs(prefix, 16, 4, w))
    mixed()
    capacity()
