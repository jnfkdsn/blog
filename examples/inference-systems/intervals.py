"""Align adjacent outputs by request and ordinal. Rounds are displayed from one."""
import argparse
from collections import Counter
from pathlib import Path
import json
from math import isclose

from compare import Clock, ROOT, data, replay, rows, workloads


def intervals(turns):
    last = {}
    for i, turn in enumerate(turns):
        for name, j, t, _ in turn["delivered"]:
            if name in last:
                k, n, u = last[name]
                assert j == n + 1 and t >= u
                yield name, j, k, i, u, t
            last[name] = i, j, t


def detail(turns, who, ordinal, clock):
    n, j, k, i, a, b = next(x for x in intervals(turns)
                             if x[:2] == (who, ordinal))
    # These records use at most one delivery per request per turn.
    assert k < i
    parts = []
    for m in range(k + 1, i + 1):
        t = turns[m]
        q = sum(size for r, h, size in t["spans"] if r == who)
        parts.append(dict(
            turn=m + 1, input=q, evicted=who in t["evict"], batch=rows(t),
            ms=t["end"] - t["start"], stream=t["evidence"].get("stream_ms"),
            spans=t["spans"], victims=t["evict"],
        ))
    return dict(name=n, output=j, previous=k + 1, gap=b - a, steps=parts,
                start=a, end=b, line=clock.line(turns[i]), lookup=clock.lookup(turns[i]))


def first_loss(turns, who):
    """Locate a lost prefix relative to the first delivery, with one-based rounds."""
    first = next(i for i, t in enumerate(turns, 1)
                 if any(r == who for r, *_ in t["delivered"]))
    lost = next((i for i, t in enumerate(turns, 1) if who in t["evict"]), None)
    return lost, first


def completions(turns):
    return {r: t for turn in turns for r, _, t, _ in turn["delivered"]}


def collect(folder):
    clock = Clock(folder / "fit.txt")
    jobs = dict(workloads("test"))["code"]
    samples = {}
    for p in ("fifo", "decode"):
        samples[p] = [replay(jobs, p, c) for c in (clock.line, clock.lookup)]
    dist = Counter()
    count = 0
    for name, _, tr in data(folder / "test.txt", "test"):
        if name != "code":
            continue
        p, ts = tr["policy"], tr["turns"]
        count += len(ts)
        dist.update(i - k for _, _, k, i, _, _ in intervals(ts))
        if p in samples:
            samples[p].append(ts)
    print("code: turns", count, "intervals by round distance", dict(dist))
    for series in samples.values():
        assert len(series) == 5
    panel = {p: {str(j): [detail(ts, "11", j, clock) for ts in series]
                 for j in (3, 86)} for p, series in samples.items()}
    for p, examples in panel.items():
        for j, series in examples.items():
            print(p, j, "line/table/device x3 (rounds, ms)",
                  [(len(d["steps"]), round(d["gap"], 2)) for d in series])
    fifo = samples["fifo"]
    print("fifo 11 (first eviction, first delivery)",
          [first_loss(ts, "11") for ts in fifo])
    table, observed = completions(fifo[1]), completions(fifo[3])
    assert table.keys() == observed.keys()
    delta = {r: t - table[r] for r, t in observed.items()}
    print("fifo device 2 - table: end, total flow (ms)",
          round(max(observed.values()) - max(table.values()), 3),
          round(sum(delta.values()), 3))
    print("completion deltas (ms)", {r: round(d, 3) for r, d in delta.items()})
    return panel


def same(a, b):
    # Regression and the event clock may differ by a few ulps across Python builds.
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, float):
        return isclose(a, b, rel_tol=1e-12, abs_tol=1e-9)
    return a == b


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dir", type=Path, default=ROOT / "results/online")
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    result = collect(args.dir)
    if args.output:
        args.output.write_text(json.dumps(result, indent=2) + "\n")
    elif args.dir == ROOT / "results/online":
        assert same(json.loads((args.dir / "gaps.json").read_text()), result)
