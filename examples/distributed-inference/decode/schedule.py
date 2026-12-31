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


# FP32, TP2, budgets in MiB after deducting scratch and other reservations.
MIB = 2**20
TABLE = 75968 * 4096
LAYER = 30 * MIB + 9216
PAGE = 16 * 4096


def capacity(split, budgets=(768, 768), verbose=True):
    """None if even the weights do not fit. A zero page capacity is different."""
    sizes = []
    for s, layers in enumerate([split, 28 - split]):
        weights = TABLE + LAYER * layers + 4096 * s
        left = budgets[s] * MIB - weights
        if left < 0:
            return None
        pages = left // (PAGE * layers)
        sizes.append(pages)
        if verbose:
            print("stage", s, "weight B", weights, "KV B/position", layers * 4096, "pages", pages)
    return min(sizes)


def feasible(budgets, pages):
    """Intersect constraints on the FIRST stage, leaving at least one layer per stage."""
    limits = [(b * MIB - TABLE - s * 4096) // (LAYER + pages * PAGE)
              for s, b in enumerate(budgets)]
    lo, hi = max(1, 28 - limits[1]), min(27, limits[0])
    return list(range(lo, hi + 1))


def route(rounds=(3, 1), ms=(3, 4), fetch=6):
    # Full batches until the indicated round. No later arrivals or interference.
    q0, q1 = [n * t for n, t in zip(rounds, ms)]
    return {"local": q0 + 4, "recompute": q1 + 16,
            "fetch after wait": q1 + fetch + 4, "prefetch": max(q1, fetch) + 4}

if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("--chains", type=int, default=2, choices=range(1, 9))
    p.add_argument("--pages", type=int, help="common page target (default 58)")
    p.add_argument("--budgets", nargs=2, type=int, metavar=("LEFT", "RIGHT"))
    p.add_argument("--rounds", nargs=2, type=int, metavar=("LOCAL", "REMOTE"))
    args = p.parse_args()
    if args.pages is not None and args.budgets is None:
        args.budgets = (768, 768)
    if args.pages is None:
        args.pages = 58
    if min([args.pages, *(args.budgets or []), *(args.rounds or [])]) < 0:
        p.error("negative pages, budgets or remaining rounds")
    if args.rounds:
        print("first token ms", route(args.rounds))
    if args.budgets:
        possible = feasible(args.budgets, args.pages)
        all_cuts = {k: capacity(k, args.budgets, False) for k in range(1, 28)}
        valid = {k: n for k, n in all_cuts.items() if n is not None}
        assert possible == [k for k, n in valid.items() if n >= args.pages]
        print("first-stage layers at target", args.pages, possible)
        print("common pages by cut (None = weights exceed budget)", all_cuts)
        print("best common pages", max(valid.values(), default=None))
    if args.rounds or args.budgets:
        raise SystemExit(0)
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
