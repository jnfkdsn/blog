"""Two-slot replacement on a trace, or a single allocation over a prefix tree."""

from functools import lru_cache
from argparse import ArgumentParser
from pages import replace
from engine.pages import reuse

COST = dict(A=8, B=3, C=6, D=4)


def optimum(trace, cost, bypass=False):
    @lru_cache(None)
    def visit(i, kept):
        if i == len(trace):
            return 0
        x = trace[i]
        if x in kept:
            return visit(i + 1, kept)
        if len(kept) < 2:
            choices = [kept | {x}]
        else:
            choices = [kept - {old} | {x} for old in sorted(kept)]
        if bypass:
            choices.append(kept)
        return cost[x] + min(visit(i + 1, next_set) for next_set in choices)

    return visit(0, frozenset())


def report(trace):
    for name in ("lru", "lfu", "cost", "twice"):
        hits, ms = replace(trace, name)
        print(name, hits, "misses", hits.count("-"), "ms", ms)
    for bypass in (False, True):
        # A one-ms improvement dominates any possible difference in miss count.
        base = len(trace) + 1
        unit = {x: 1 for x in COST}
        mixed = {x: c * base + 1 for x, c in COST.items()}
        ms, miss = divmod(optimum(trace, mixed, bypass), base)
        print(
            "allow bypass" if bypass else "always admit",
            "min misses",
            optimum(trace, unit, bypass),
            "min ms",
            ms,
            "misses at min ms",
            miss,
        )


def allocate(node, cap, tables):
    """At most j pages below this node, including it. Ancestors already present."""
    name, saved, children = node
    # Either omit this subtree or spend a page on this node before taking children.
    best = [0] + [saved] * cap
    for branch in children:
        other = allocate(branch, cap, tables)
        best = [0] + [
            max(best[j - k] + other[k] for k in range(j)) for j in range(1, cap + 1)
        ]
    tables[name] = best
    return best


def tree_example():
    a, b = [4, 7, 2, 9, 5, 8], [4, 7, 3, 9, 5, 8]
    for suffix in ([10], []):
        # Cache holds only KV. Each query needs its final input row for logits.
        limits = [reuse(ids, ids + suffix, 2)[2] for ids in (a, b)]
        print("known suffix", suffix, "reusable tokens", limits)
        v = ("v", 1, [("zA", 4 if limits[0] >= 6 else 0, [])])
        w = ("w", 3, [("zB", 1 if limits[1] >= 6 else 0, [])])
        tables = {}
        allocate(("u", 2, [v, w]), 3, tables)
        for name, values in tables.items():
            print(name, "savings at 0 through 3 pages", values)

if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("trace", nargs="?", default=None)
    p.add_argument("--tree", action="store_true", help="static allocation on two paths")
    a = p.parse_args()
    if a.tree:
        if a.trace is not None:
            p.error("use --tree without a trace")
        tree_example()
        raise SystemExit
    if a.trace is None:
        a.trace = "ABABCDABAB"
    if not 1 <= len(a.trace) <= 100 or set(a.trace) - COST.keys():
        p.error("give 1 to 100 letters from ABCD")
    report(a.trace)
