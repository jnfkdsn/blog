"""Finite domains and a deterministic service model. Times are invented ticks."""
import argparse
from dataclasses import dataclass
from itertools import product

DOMAIN = list(product(range(2, 9), (0, 4, 8, 12)))
HISTORY = (5, 5, 5, 7, 4, 5)


def bind(x, residual):
    if len(x) != 2 or any(type(i) is not int for i in (*x, *residual)):
        raise ValueError("dimensions")
    m, k = x
    if not (2 <= m <= 8 and k == 3 and residual == (m, 2)):
        raise ValueError("inconsistent symbols")
    return (m, 2), 8*m


def compact(mask):
    # Exclusive ranks and logical row count, for the data-dependent case.
    out = []
    count = 0
    for keep in mask:
        out.append(count)
        count += int(keep)
    return out, count


def classify(order):
    guards = {"B": lambda m,d: m % 4 == 0 and d == 0,
              "E": lambda m,d: m == 8, "G": lambda m,d: True}
    groups = {name: [] for name in order + "-"}
    for x in DOMAIN:
        winner = next((name for name in order if guards[name](*x)), "-")
        groups[winner].append(x)
    return {k: len(v) for k,v in groups.items()}


@dataclass(frozen=True)
class Visit:
    rows: int
    arrival: int
    select: int
    wait: int
    path: str
    end: int


def simulate(policy, history=HISTORY, gap=4, build=10):
    # The generic code already exists. Exactly one optional compilation
    # can be purchased. Jobs are validated at the end of their build time.
    if policy not in ("base", "range", "ahead", "block", "async", "failed"):
        raise ValueError("policy")
    before = {"range": 8, "ahead": build}.get(policy, 0)
    finish = 0
    ready = 0 if policy == "ahead" else None
    visits = []
    for index,m in enumerate(history):
        bind((m,3), (m,2))
        arrival = index*gap
        t = max(arrival, finish)
        wait = 0
        path, duration = "G", 6
        if policy == "range" and m >= 4:
            path, duration = "R", 4
        if m == 5:
            if ready is None and policy in ("block", "async", "failed"):
                ready = t + build
                if policy == "block":
                    wait = build
            if ready is not None and ready <= t+wait and policy != "failed":
                path, duration = "E", 2
        finish = t + wait + duration
        visits.append(Visit(m, arrival, t, wait, path, finish))
    cost = before + (build if policy != "ahead" and ready is not None else 0)
    return before, cost, visits


def show(gap, build):
    for order in ("BEG", "EBG", "GBE", "BE", "EG", "G"):
        print(order, classify(order))
    print("policy  versions  before  compiler  blocked  end  sum(response)")
    for policy in ("base", "range", "ahead", "block", "async", "failed"):
        before, cost, v = simulate(policy, gap=gap, build=build)
        print(policy, "".join(i.path for i in v), before, cost,
              sum(i.wait for i in v), v[-1].end, sum(i.end-i.arrival for i in v))
        if policy in ("block", "async"):
            print("  select", [i.select for i in v], "end", [i.end for i in v])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--gap", type=int, default=4)
    cli.add_argument("--build", type=int, default=10)
    a = cli.parse_args()
    if min(a.gap, a.build) < 0:
        cli.error("times must be nonnegative")
    show(a.gap, a.build)
