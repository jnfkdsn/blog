"""Top-k, per-expert load and minimum transfers under two initial placements."""

import json
from collections import Counter
from pathlib import Path

from trial_files import DATA

ROOT = Path(__file__).resolve().parent


def main():
    b = json.loads((ROOT / "case.json").read_text())["beta"]
    data = json.loads((DATA / "router.json").read_text())
    assert data["layer"] == b["dense_layers"]
    per = 3 * b["width"] * b["expert_ffn"] * b["bytes"] // 2**20
    print(
        "expert MiB",
        per,
        "all routed FFNs",
        per * (b["layers"] - b["dense_layers"]) * b["experts"],
    )
    print(
        "KV bytes per position",
        2 * len(b["full_zero_based"]) * b["kv_heads"] * b["head_dim"] * b["bytes"],
    )
    print(
        "conv KiB per request",
        (b["layers"] - len(b["full_zero_based"]))
        * b["conv_slots"]
        * b["width"]
        * b["bytes"]
        // 1024,
    )
    rows = []
    for score in data["scores"]:
        assert len(score) == b["experts"]
        ix = sorted(range(len(score)), key=score.__getitem__, reverse=True)
        assert score[ix[b["top"] - 1]] > score[ix[b["top"]]]
        rows.append(ix[: b["top"]])
        print(*rows[-1])
    assert len(rows) == b["requests"]
    row = data["scores"][2]
    order = sorted(range(len(row)), key=row.__getitem__, reverse=True)
    a, c = order[b["top"] - 1 : b["top"] + 1]
    print("row 3 at cutoff", a, row[a], c, row[c], "margin", row[a] - row[c])
    for name, routes in (("repeat", rows[:1] * len(rows)), ("different", rows)):
        load = Counter(sum(routes, []))
        print(
            name,
            "assignments",
            load.total(),
            "unique",
            len(load),
            "weights MiB",
            per * len(load),
        )
        print(
            "  peak",
            max(load.values()),
            "on",
            sorted(i for i in load if load[i] == max(load.values())),
        )
        for start in (0, 8):
            here = set(range(start, start + 8))
            misses = load.keys() - here
            print(
                "  first",
                start,
                "resident used",
                sorted(load.keys() & here),
                "missing",
                len(misses),
                "transfer MiB",
                per * len(misses),
            )


if __name__ == "__main__":
    main()
