"""Small deterministic models. Times are assumptions, not benchmarks."""

from argparse import ArgumentParser
from itertools import product
from math import ceil


def timeline(chains, count, first=2, wire=1, last=3, feedback=2, *, fence=False):
    idle = [0, 0, 0]
    ready = [0] * chains
    for i in range(count):
        k = i % chains
        if fence and k == 0:
            ready = [max(ready)] * chains
        time = ready[k]
        spans = []
        for s, cost in enumerate([first, wire, last]):
            start = max(idle[s], time)
            idle[s] = time = start + cost
            spans.append([start, time])
        ready[k] = time + feedback
        yield k, spans, ready[k]


def accept(hits, pending, proposed, predictions):
    # Greedy verification. Positions [0,min(hits)) are reusable on both stages.
    assert len(proposed) + 1 == len(predictions)
    accepted = 0
    for x, y in zip(proposed, predictions):
        if x != y:
            break
        accepted += 1
    start = min(hits)
    writes = [pending] + proposed
    return dict(
        restart=start,
        tentative=start + len(writes),
        kept=writes[: accepted + 1],
        committed=start + accepted + 1,
        next_token=predictions[accepted],
    )


def tail():
    for shift in (0, 1):
        times = [(1 + 8 * (j == 0), 1 + 8 * (j == shift)) for j in range(100)]
        maxima = sorted(map(max, times))
        print(
            "paired" if not shift else "apart",
            "p99",
            maxima[98],
            "mean",
            sum(maxima) / 100,
            "mean wait per pair",
            sum(abs(x - y) for x, y in times) / 100,
        )
    for parity in (0, 1):
        rows = [t for t in product(range(2), repeat=3) if sum(t) % 2 == parity]
        print("parity", parity, "any slow", sum(map(max, rows)) / len(rows))


def grid(striped, batches):
    def rank(d, s, t):
        return (4 * t + 2 * d + s) if striped else (4 * s + 2 * d + t)

    cut = [0, 0]

    def send(a, b, n):
        if a // 4 != b // 4:
            cut[a // 4] += n

    for d, count in enumerate(batches):
        print("DP", d, "TP groups", [[rank(d, s, t) for t in (0, 1)] for s in (0, 1)])
        for _ in range(count):
            for t in (0, 1):
                p, q = rank(d, 0, t), rank(d, 1, t)
                send(p, q, 4096 + 64)
                send(q, p, 80)
                send(p, rank(d, 0, 1 - t), 57 * 4096)
                send(q, rank(d, 1, 1 - t), 57 * 4096 + 24)
    print("left to right, right to left", cut)
    return cut


def capacity(split):
    # FP32, TP2. Independent budgets AFTER fixed scratch and reserves.
    sizes = []
    for s, layers in enumerate([split, 28 - split]):
        weights = 75968 * 4096 + layers * (30 * 2**20 + 9216) + 4096 * s
        per_token = layers * 4096
        pages = (768 * 2**20 - weights) // (16 * per_token)
        sizes.append(pages)
        print(
            "stage", s, "weight B", weights, "KV B/position", per_token, "pages", pages
        )
    return min(sizes)


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("--chains", type=int, default=2, choices=range(1, 9))
    args = p.parse_args()
    for chain, spans, end in timeline(args.chains, 6):
        print(chain, spans, "feedback", end)
    print(
        "two chains with round barrier",
        [end for _, _, end in timeline(2, 6, fence=True)],
    )
    print("B", accept([9, 7], 11864, [646, 12, 50], [646, 975, 60, 29]))
    tail()
    for striped in (False, True):
        grid(striped, [2, 1])
    for cut in (13, 14, 15):
        print("cut", cut, "common pages", capacity(cut))
    print("live pages with A", sum(ceil(i / 16) for i in [33, 9, 2, 3, 3]))
