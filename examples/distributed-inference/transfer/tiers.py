"""Marginal saved compute and transfer cost. All times are illustrative."""
from itertools import combinations


def load(hits, rate, wait=0):
    # Four 2 MiB blocks. Fetch sequentially via independent host and remote links.
    # Host covers blocks 0,1. Remote contains 2,3. One shared install queue.
    # No consumer starts until all chosen blocks are installed.
    ready = 0
    for i in range(hits):
        done = (i+1) if i < 2 else wait + (i-1)*2/rate
        ready = max(ready, done) + .5
    suffix = sum([2, 3, 4, 5][hits:])
    return (ready + suffix + .5) if hits else suffix  # lookup costs .5


def savings(kept):
    # One forecast window, fresh full resident hit saves 1 ms per useful block.
    total = 0
    for path, count in [("abc", 5), ("ad", 4), ("ef", 6)]:
        for name in path:
            if name not in kept:
                break
            total += count
    return total


if __name__ == "__main__":
    for rate, wait in [(2, 0), (.25, 0), (2, 10), (4/11, 0)]:
        print("MiB/ms, wait, costs", rate, wait, [load(n, rate, wait) for n in range(5)])
    for n in (2, 3, 4):
        options = [(savings(t), "".join(t)) for t in combinations("abcdef", n)]
        best = max(v for v, t in options)
        print("slots", n, "savings", best, [t for v, t in options if v == best])
    print("keep abc", savings("abc"), "keep bcf", savings("bcf"))
