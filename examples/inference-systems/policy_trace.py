"""Reproduce the decisions, delivery curves, and figures in chapter 20."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from compare import Clock, ROOT, POLICIES, data, replay, stats, workloads, divergence


def card(s):
    return {k: round(v, 2) for k, v in s.items() if isinstance(v, (float, int))}


def difference(a, b):
    for i, (t, u) in enumerate(zip(a, b), 1):
        if (sorted(t["spans"]), t["evict"]) != (sorted(u["spans"]), u["evict"]):
            return i
    return None if len(a) == len(b) else min(len(a), len(b)) + 1


def show(ts, a, b):
    for i in range(a - 1, b):
        t = ts[i]
        print(
            i + 1,
            round(t["start"], 3),
            t["spans"],
            "drop",
            t["evict"],
            "emit",
            [(n, j) for n, j, _, _ in t["delivered"]],
        )


def overview(folder, details=False):
    c = Clock(folder / "fit.txt")
    totals = {}
    for name, jobs in workloads("test"):
        if name == "check":
            continue
        totals[name] = {p: [] for p in POLICIES}
        for cost in (c.line, c.lookup):
            sims = {p: replay(jobs, p, cost) for p in POLICIES}
            for p, ts in sims.items():
                totals[name][p].append(card(stats(jobs, ts)))
            if details:
                a, b = sims["fifo"], sims["decode"]
                print(
                    name,
                    cost.__name__,
                    "first order/membership",
                    divergence(a, b),
                    difference(a, b),
                )
                if name == "code" and cost == c.line:
                    print("FIFO")
                    show(a, 151, 156)
                    print("decode")
                    show(b, 151, 156)
                    x, y = (stats(jobs, ts) for ts in (a, b))
                    for i, (before, after) in enumerate(zip(x["flows"], y["flows"])):
                        if abs(before - after) > 1e-6:
                            begin = [j["first"][i] + jobs[i][0] for j in (x, y)]
                            print(i, "first at", *[round(t, 2) for t in begin],
                                  "earlier by", round(before - after, 2), "ms")
    by_policy = defaultdict(list)
    for name, jobs, tr in data(folder / "test.txt", "test"):
        if name == "check":
            continue
        p, ts = tr["policy"], tr["turns"]
        totals[name][p].append(card(stats(jobs, ts)))
        by_policy[name, p].append(ts)
        if details:
            print(
                name,
                p,
                "first 3 starts",
                [round(t["start"], 3) for t in ts[:3]],
                "evictions",
                sum(len(t["evict"]) for t in ts),
            )
    for k, rs in by_policy.items():
        if len(rs) != 3:
            raise ValueError("expected three independent observations")
        if details:
            print(k, "first change vs run 1", [difference(rs[0], r) for r in rs[1:]])
    return totals


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dir", type=Path, default=ROOT / "results/online")
    cli.add_argument("--steps", action="store_true")
    a = cli.parse_args()
    print(json.dumps(overview(a.dir, a.steps), separators=(",", ":")))
