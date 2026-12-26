"""Reconstruct retrieval from the returned vectors, including a broken mask."""

import json
from math import fsum, sqrt

from trial_files import DATA


def dot(x, y):
    return fsum(a * b for a, b in zip(x, y, strict=True))


def main():
    data = json.loads((DATA / "embed.json").read_text())
    lengths = list(map(len, data["ids"][:4]))
    print("lengths", lengths, "query", len(data["ids"][4]), "dim", len(data["query"]))
    print("useful rows, pairs", sum(lengths), sum(n * n for n in lengths))
    pre = data["prefix"]
    print(
        "common prefix",
        pre["shared"],
        "embedding/layer1/final max gap",
        [round(pre["gaps"][i], 6) for i in (0, 1, -1)],
    )
    q = data["query"]
    baseline = data["plans"]["single"]["vectors"]
    assert abs(dot(q, q) - 1) < 1e-5
    for name, plan in data["plans"].items():
        rows = pairs = 0
        assert sorted(sum(plan["groups"], [])) == list(range(4))
        for group in plan["groups"]:
            w = max(lengths[i] for i in group)
            rows += len(group) * w
            pairs += len(group) * w * w
        v = plan["vectors"]
        assert all(len(x) == len(q) == 512 and abs(dot(x, x) - 1) < 1e-5 for x in v)
        scores = [dot(q, x) for x in v]
        order = sorted(range(4), key=scores.__getitem__, reverse=True)
        change = [
            sqrt(fsum((a - b) ** 2 for a, b in zip(x, y, strict=True)))
            for x, y in zip(v, baseline, strict=True)
        ]
        if name != "open_pad":
            assert max(change) < 1e-4
        print(name, "rows", rows, "pairs", pairs, "scores", *(f"{x:.6f}" for x in scores))
        print(
            "  order",
            *(i + 1 for i in order),
            "margin",
            round(scores[order[0]] - scores[order[1]], 6),
            "L2 shifts",
            *(f"{x:.2e}" for x in change),
        )


if __name__ == "__main__":
    main()
