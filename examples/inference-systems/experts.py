"""Group real first-layer routes. Scalar experts stand in only for the dispatch check."""

import json
from collections import Counter, defaultdict
from math import fsum
from pathlib import Path

ROOT = Path(__file__).parent


def groups(routes, weights, size):
    result = []
    for start in range(0, len(routes), size):
        block = defaultdict(list)
        for i in range(start, min(len(routes), start + size)):
            for expert, w in zip(routes[i], weights[i], strict=True):
                block[expert].append((i, w))
        result.append(dict(block))
    return result


def summary(routes, weights, size):
    blocks = groups(routes, weights, size)
    counts = Counter(e for b in blocks for e in b)
    visits = sum(counts.values())
    rows = [len(v) for b in blocks for v in b.values()]
    assert sum(rows) == sum(map(len, routes))
    return [
        size,
        [len(b) for b in blocks],
        visits,
        len(counts),
        visits - len(counts),
        rows.count(1),
        max(rows),
    ]


def check_dispatch(item):
    # A small nonconstant function detects misrouted IDs and missing weights.
    ids, routes, weights = item["ids"], item["routes"], item["weights"]

    def expert(e, i):
        return (ids[i] + 1) * (e + 1) + i

    by_row = [
        fsum(w * expert(e, i) for e, w in zip(r, weights[i], strict=True))
        for i, r in enumerate(routes)
    ]
    for size in (1, 8, 16, 32, len(ids)):
        parts = [[] for _ in ids]
        for batch in groups(routes, weights, size):
            for e, rows in batch.items():
                for i, w in rows:
                    parts[i].append(w * expert(e, i))
        assert [fsum(v) for v in parts] == by_row
        print(*summary(routes, weights, size))


if __name__ == "__main__":
    trace = json.loads((ROOT / "results/online/routes.json").read_text())
    for label, r in trace["requests"].items():
        assert (
            len(r["routes"]) == len(r["ids"]) == len(r["weights"]) == len(r["chunk16"])
        )
        for experts, weights in zip(r["routes"], r["weights"]):
            assert len(set(experts)) == len(experts) == len(weights) == trace["k"]
            assert min(experts) >= 0 and max(experts) < trace["experts"]
            assert min(weights) >= 0 and abs(sum(weights) - 1) < 1e-5
        changed = sum(set(a) != set(b) for a, b in zip(r["routes"], r["chunk16"]))
        assert changed == r["changed_sets"]
        print(label, len(r["ids"]), "changed", changed)
        print(
            "size | per-block distinct | visits | union | repeats | singleton groups | max rows"
        )
        check_dispatch(r)
