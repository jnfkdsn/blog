"""Marginal saved compute and transfer cost. All times are illustrative."""
from argparse import ArgumentParser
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


# Each letter names a unique prefix node. The two roots have a virtual parent "".
CHILDREN = {"": "ae", "a": "bd", "b": "c", "e": "f"}


def savings(kept, ef=6, cost_f=1):
    """Replay requests from the root. A missing parent blocks the rest of a path."""
    total = 0
    for path, count in [("abc", 5), ("ad", 4), ("ef", ef)]:
        for node in path:
            if node not in kept:
                break
            total += count * (cost_f if node == "f" else 1)
    return total


def plan(slots, ef=6, cost_f=1):
    """At most slots pages. Return the chosen pages and every subtree's table."""
    visits = dict(a=9, b=5, c=5, d=4, e=ef, f=ef)
    table, assigned = {}, {}

    def build(v):
        g = [0] * (slots + 1)
        for u in CHILDREN.get(v, ""):
            build(u)
            # Use the previous row for every split so we cannot buy u twice.
            choices = []
            new = []
            for s in range(slots + 1):
                values = [g[s - j] + table[u][j] for j in range(s + 1)]
                best = max(values)
                new.append(best)
                choices.append(values.index(best))
            assigned[u] = choices  # u has exactly one parent
            g = new
        if v:
            gain = visits[v] * (cost_f if v == "f" else 1)
            table[v] = [0] + [gain + z for z in g[:-1]]
        else:
            table[v] = g

    def recover(v, budget):
        if not budget:
            return
        if v:  # real roots cost one slot, the virtual root costs none
            if not table[v][budget]:
                return
            yield v
            budget -= 1
        for u in reversed(CHILDREN.get(v, "")):
            take = assigned[u][budget]
            yield from recover(u, take)
            budget -= take

    build("")
    return "".join(sorted(recover("", slots))), table


def compare(k, ef, cost_f):
    kept, table = plan(k, ef, cost_f)
    # Independent exhaustive baseline, including disconnected, unusable pages.
    values = {t: savings(t, ef, cost_f)
              for size in range(k + 1) for t in combinations("abcdef", size)}
    best = max(values.values())
    assert len(kept) <= k and savings(kept, ef, cost_f) == table[""][k] == best
    print("slots", k, "ef requests", ef, "cost_f", cost_f)
    print("a", table["a"], "e", table["e"])
    print("by slots given to a", [table["a"][j] + table["e"][k-j] for j in range(k+1)])
    print("recovered", kept or "-", "saved ms", best, "all optima",
          ["".join(t) for t, value in values.items() if value == best])


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--slots", type=int, choices=range(7), help="page capacity")
    parser.add_argument("--ef", type=int, default=6, help="predicted requests for ef")
    parser.add_argument("--cost-f", type=int, default=1, help="ms saved per hit of f")
    args = parser.parse_args()
    if args.ef < 0 or args.cost_f < 1:
        parser.error("use a nonnegative request count and a positive cost")
    if args.slots is None:
        for rate, wait in [(2, 0), (.25, 0), (2, 10), (4/11, 0)]:
            print("MiB/ms, wait, costs", rate, wait, [load(n, rate, wait) for n in range(5)])
        print("keep abc", savings("abc"), "keep bcf", savings("bcf"))
    for n in ((2, 3, 4) if args.slots is None else [args.slots]):
        compare(n, args.ef, args.cost_f)
