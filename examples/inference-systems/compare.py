"""Chapter 20. Fit on independent runs, then replay each policy on its own clock."""

import argparse
import json
from collections import defaultdict
from itertools import pairwise
from math import ceil
from pathlib import Path
from statistics import linear_regression, median

from engine.iteration import Engine, Request
from engine.pages import Pool
from engine.teaching import simulate
from observe import reconstruct, records
from policies import CHUNK, PAGES, POLICIES, ROOT, ROWS, Planner, workloads


class Dry:
    """Use real page decisions. Generated IDs are irrelevant under fixed counts."""

    def __init__(self):
        self.pool = Pool(PAGES, 16)

    def run(self, prefixes, plan, take):
        for name, ids in prefixes.items():
            q = len(ids) - self.pool.current(name).length
            draft = self.pool.reserve(name, q, None)
            self.pool.finish(name, draft)
        return {n: 0 for n in plan["next"]}, [], {}


def shape(t):
    return tuple((h, q) for _, h, q in t["spans"]), len(t["take"])


def key(t):
    spans, outputs = shape(t)
    q = sum(s for _, s in spans)
    singles = sum(s == 1 for _, s in spans)
    phase = (
        "single"
        if singles == len(spans)
        else "mixed" if singles else "project" if outputs else "body"
    )
    return phase, q.bit_length(), max(h for h, _ in spans) // 512, outputs


def rows(t):
    return sum(q for _, _, q in t["spans"])


def data(file, part):
    expected = dict(workloads(part))
    seen = set()
    for name, cases, trace, model in records(file):
        jobs = [[v["at"], v["length"], v["limit"]] for v in cases.values()]
        assert jobs == expected[name]
        assert (trace["budget"], trace["chunk"], trace["pages"], trace["width"]) == (
            ROWS,
            CHUNK,
            PAGES,
            16,
        )
        assert not trace["stop_ids"] and not trace["rejected"]
        reconstruct(
            cases, trace, model
        )  # verify slots, rows, progress, delivery, release
        seen.add(name)
        yield name, jobs, trace
    assert seen == expected.keys()


class Clock:
    def __init__(self, file):
        values = defaultdict(list)
        self.shapes = set()
        x, y = [], []
        for _, _, tr in data(file, "fit"):
            for t in tr["turns"]:
                ms = t["end"] - t["start"]
                k = key(t)
                for a in (k, k[:1], ()):
                    values[a].append(ms)
                self.shapes.add(shape(t))
                x.append(rows(t))
                y.append(ms)
        self.points = len(x)
        self.m, self.b = linear_regression(x, y)
        self.table = {a: median(v) for a, v in values.items()}

    def line(self, t):
        return max(0.01, self.b + self.m * rows(t))

    def lookup(self, t):
        k = key(t)
        return self.table.get(k, self.table.get(k[:1], self.table[()]))


def replay(jobs, policy, cost, *, planner=None, budget=ROWS, initial=None):
    """Independent event clock. Optional private warm histories are ready on arrival."""
    engine = Engine(Dry(), budget, CHUNK, policy, Planner() if planner is None else planner)
    t, i, turns = 0, 0, []
    assert all(a[0] <= b[0] for a, b in pairwise(jobs))
    while engine.active or i < len(jobs):
        warm = {}
        if not engine.active:
            t = max(t, jobs[i][0])
        while i < len(jobs) and jobs[i][0] <= t:
            _, p, g = jobs[i]
            if not engine.accept(Request(str(i), [0] * p, g)):
                raise ValueError("rejected request")
            h = (initial or {}).get(str(i), 0)
            if h:
                if not 0 < h < p or h % engine.pool.width:
                    raise ValueError("invalid warm prefix")
                # No sharing or transfer latency. Charge the prefix's resident pages.
                table = engine.pool.reserve(str(i), h, None)
                engine.pool.finish(str(i), table)
                warm[str(i)] = h
            i += 1
        event = engine.turn()
        if not event or len(turns) >= 10000:
            raise RuntimeError("unfinished run")
        if warm:
            event["warm"] = warm
        event["start"] = t
        duration = cost(event)
        if duration <= 0:
            raise ValueError("turns must take positive time")
        t += duration
        event["end"] = t
        event["delivered"] = [[n, j, t, None] for _, n, j, _ in event["emit"]]
        event["peak"] = PAGES - len(engine.pool.free())
        for _, n, j, _ in event["emit"]:
            if j == jobs[int(n)][2]:
                engine.drop(n)
        turns.append(event)
    assert len(engine.pool.free()) == PAGES
    return turns


def stats(jobs, turns):
    times = [[] for _ in jobs]
    for event in turns:
        for name, j, t, _ in event["delivered"]:
            assert len(times[int(name)]) + 1 == j
            times[int(name)].append(t)
    assert [len(v) for v in times] == [g for _, _, g in jobs]
    gaps = [b - a for v in times for a, b in pairwise(v)]
    first = [v[0] - j[0] for v, j in zip(times, jobs)]
    flow = [v[-1] - j[0] for v, j in zip(times, jobs)]
    return dict(
        n=len(times),
        outputs=sum(map(len, times)),
        ttft=sum(first) / len(first),
        gap=max(gaps, default=None),
        flow=sum(flow),
        end=max(v[-1] for v in times),
        window=sum(t < 1000 for v in times for t in v),
        extra=sum(map(rows, turns)) - sum(p + g - 1 for _, p, g in jobs)
        + sum(sum(t.get("warm", {}).values()) for t in turns),
        peak=max(
            t["peak"] if "peak" in t else sum(map(len, t["tables"].values()))
            for t in turns
        ),
        queue=max(
            sum(at <= t["start"] < v[-1] for (at, _, _), v in zip(jobs, times))
            for t in turns
        ),
        turns=len(turns),
        arrivals=[a for a, _, _ in jobs],
        first=first,
        flows=flow,
    )


def short(s):
    return " ".join(
        f"{k}={v:.2f}" if isinstance(v, float) else f"{k}={v}"
        for k, v in s.items()
        if not isinstance(v, list)
    )


def divergence(a, b):
    for k, (t, u) in enumerate(zip(a, b), 1):
        if (t["spans"], t["evict"]) != (u["spans"], u["evict"]):
            return k, [(round(v["start"], 3), v["spans"], v["evict"]) for v in (t, u)]
    return None if len(a) == len(b) else (min(len(a), len(b)) + 1, "length")


def predict(clock, output=None):
    out = {}
    for name, jobs in workloads("test"):
        if name == "check":
            continue
        for policy in POLICIES:
            for c in (clock.line, clock.lookup):
                turns = replay(jobs, policy, c)
                s = stats(jobs, turns)
                print(name, policy, c.__name__, short(s))
                out[f"{name}/{policy}/{c.__name__}"] = s
    if output:
        output.write_text(json.dumps(out, indent=2) + "\n")


def evaluate(clock, test):
    errors = defaultdict(list)
    for name, jobs, tr in data(test, "test"):
        turns, p = tr["turns"], tr["policy"]
        for t in turns:
            errors[name].append(t)
            if shape(t) not in clock.shapes:
                errors[name + "/new"].append(t)
        sim = replay(jobs, p, clock.lookup)
        print(
            name,
            p,
            short(stats(jobs, turns)),
            "first difference",
            divergence(sim, turns),
        )
    for name, group in errors.items():
        miss = sum(key(t) not in clock.table for t in group)
        for c in (clock.line, clock.lookup):
            diffs = [c(t) - (t["end"] - t["start"]) for t in group]
            err = sorted(map(abs, diffs))
            print(
                name,
                c.__name__,
                len(err),
                "fallback",
                miss,
                "bias/MAE/p50/p90 ms",
                *(
                    round(v, 2)
                    for v in (
                        sum(diffs) / len(err),
                        sum(err) / len(err),
                        err[ceil(0.5 * len(err)) - 1],
                        err[ceil(0.9 * len(err)) - 1],
                    )
                ),
            )


def small():
    for arrival in (4, 10):
        for pages, mode in [
            (5, "evict"),
            (5, "wait"),
            (6, "evict"),
            (3, "wait"),
            (3, "evict"),
            (3, "reserve"),
        ]:
            result = simulate(pages, mode, arrival)
            times = {n: [] for n in "ABC"}
            for t in result["rounds"]:
                for _, n, _, _ in t["emit"]:
                    times[n].append(t["end"])
            print(arrival, pages, mode, times, result["status"], end=" ")
            if result["status"] == "finished":
                print(
                    sum(len(t["rows"]) for t in result["rounds"]),
                    sum(v[-1] for v in times.values()) - arrival,
                    max(b - a for v in times.values() for a, b in pairwise(v)),
                )
            else:
                print("at", result["at"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["small", "predict", "evaluate"])
    cli.add_argument("--dir", type=Path, default=ROOT / "results/online")
    cli.add_argument("--output", type=Path)
    a = cli.parse_args()
    if a.action == "small":
        small()
    else:
        clock = Clock(a.dir / "fit.txt")
        print(
            "fit",
            clock.points,
            "shapes",
            len(clock.shapes),
            "ms",
            clock.b,
            "+",
            clock.m,
            "* rows",
        )
        if a.action == "predict":
            predict(clock, a.output)
        else:
            evaluate(clock, a.dir / "test.txt")
