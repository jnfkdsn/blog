"""Derive the two plots and first allocation shortfall for FIFO, private pages."""

from collections import defaultdict
import json
from pathlib import Path

from observe import reconstruct, records

ROOT = Path(__file__).parent / "results"


def curve(file):
    name, cases, trace, model = next(records(file))
    data = reconstruct(cases, trace, model)
    assert name == "steady" and trace["policy"] == "evict"
    width = trace["width"]
    # A previously reached position is work repeated, even after several evictions.
    high = defaultdict(int)
    known = {n: c["length"] for n, c in cases.items()}
    done, alive = {}, {}
    points = []
    for k, (event, stats) in enumerate(
        zip(trace["turns"], data["history"], strict=True)
    ):
        for n, _, _, i in trace["arrivals"]:
            if i == k:
                alive[n] = None
        repeated = 0
        for n in event["evict"]:
            done[n] = 0
        for n, h, q in event["spans"]:
            repeated += min(h + q, high[n]) - h
            high[n] = max(high[n], h + q)
        # In FIFO order, compare the available input and remaining row limit
        # to the actual grant. Report only the first shortfall, not a sum.
        left = trace["budget"]
        granted = {n: q for n, h, q in event["spans"]}
        short = None
        for n in alive:
            if n in event["evict"]:
                continue
            h = done.get(n, 0)
            want = min(left, trace["chunk"], known[n] - h)
            q = granted.get(n, 0)
            if q < want and short is None:
                miss = (h + want - 1) // width + 1 - len(event["tables"].get(n, []))
                assert miss > 0
                short = [n, want, q, miss]
            done[n] = h + q
            left -= q
        for _, n, _, _ in event["emit"]:
            known[n] += 1
        for n in event["exit"]:
            del alive[n]
        points.append(
            [
                round(stats[1], 2),
                trace["pages"] - stats[4],
                repeated,
                stats[2],
                stats[3],
                short,
            ]
        )
    assert sum(p[2] for p in points) == data["lost"]
    return points


if __name__ == "__main__":
    print(
        json.dumps(
            {600: curve(ROOT / "high.txt"), 200: curve(ROOT / "tight.txt")},
            separators=(",", ":"),
        )
    )
