"""Read only task inputs by default. --short gives calibration, --reveal checks forecasts."""

import argparse
import json
from pathlib import Path
from statistics import median

from trial_files import DATA

ROOT = Path(__file__).resolve().parent


def costs(a):
    n, d, w = a["layers"], a["width"], a["head_dim"]
    assert d == w * a["query_heads"] and a["tied"] and a["append"] == 1
    kv = 2 * n * a["kv_heads"] * w * a["bytes"]
    per = 2 * d * d + 2 * d * w * a["kv_heads"] + 3 * d * a["ffn"]
    weights = (n * per + a["vocab"] * d) * a["bytes"]
    print("one KV position", kv, "B, append", kv * a["requests"] // 1024, "KiB")
    print(
        "matrices",
        weights // 2**20,
        "MiB, linear GFLOP",
        2 * a["requests"] * weights / a["bytes"] / 1e9,
    )
    old = []
    for length in a["history"]:
        old.append(a["requests"] * length * kv)
        print(
            "history",
            length,
            "MiB",
            old[-1] // 2**20,
            "attention GFLOP",
            4 * d * n * a["requests"] * (length + 1) / 1e9,
        )
    return kv, weights + ((2 * n + 1) * d * a["bytes"]), (weights + old[1]) / (weights + old[0])


def compare(case, raw):
    kv, total, ratio = costs(case)
    assert raw["model_bytes"] == total
    free = case["capacity_gib"] * 2**30 - total
    now = max(case["history"]) + case["append"]
    full = case["context"]
    assert full >= now
    slots = free // kv
    safe = 0 if slots < full else 1 + (slots - full) // now
    print(
        "positions",
        slots,
        "one step",
        slots // now,
        "can finish in order",
        safe,
        "all at capacity",
        slots // full,
    )
    print(
        "first finish needs",
        (safe - 1) * now + full,
        "vs",
        safe * now + full,
        "for one extra request",
    )
    d = case["width"]
    linear = 2 * case["requests"] * (total // case["bytes"] - (2 * case["layers"] + 1) * d)
    cost = [
        linear + 4 * d * case["layers"] * case["requests"] * (h + 1) for h in case["history"]
    ]
    compute = cost[1] / cost[0]
    print("bytes", total, "ratio", round(ratio, 5))
    for i, trial in enumerate([raw["trials"][:5], raw["trials"][5:]], 1):
        by_name = {r["case"]: r for r in trial}
        assert len(by_name) == 5
        assert len({by_name[k]["kv"] for k in ("even", "mix", "split")}) == 1
        for row in trial:
            assert sum(b * (h + 1) * kv for b, h in row["shape"]) == row["kv"]
            assert sum(b for b, h in row["shape"]) == case["requests"]
            assert len(row["graph"]) == len(row["eager"]) == 15
        for mode in ("eager", "graph"):
            a, b, c, d, e = (
                median(by_name[k][mode]) for k in ("short", "long", "even", "split", "mix")
            )
            err = abs(ratio * a - b) / b
            gap = abs(c - e) / min(c, e)
            print(i, mode, "short long even split mix", *(f"{x:.3f}" for x in (a, b, c, d, e)))
            print(
                f"  L/S {b / a:.3f}, predicted {ratio * a:.3f} ms, error {err:.1%}, pass {err <= 0.2}"
            )
            print(
                f"  even/mix gap {gap:.1%}, pass {gap <= 0.1}, split/mix gap {abs(d - e) / min(d, e):.1%}"
            )
            print(f"  split - even {d - c:.3f} ms")
            print(
                f"  post hoc arithmetic forecast {compute * a:.3f} ms, signed deviation {compute * a / b - 1:.1%}"
            )
        split = by_name["split"]
        check = split["split_check"]
        print(
            "  split max TV",
            round(max(check["tv"]), 6),
            "changed winners (one-based)",
            [
                (j, a, b)
                for j, (a, b) in enumerate(
                    zip(check["unsplit_top"], split["top"], strict=True), 1
                )
                if a != b
            ],
        )
    for ref in (raw["reference"], json.loads((DATA / "reference.json").read_text())):
        print(
            "reference full",
            ref["full"],
            "step",
            ref["step"],
            "max TV",
            format(max(ref["tv"]), ".6g"),
        )
    probe = json.loads((DATA / "isolate.json").read_text())["layers"]
    print(
        "attention 0", probe[0], "layers with differences", sum(r["changed"] > 0 for r in probe)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--short", action="store_true")
    choice.add_argument("--reveal", action="store_true")
    args = parser.parse_args()
    if not (args.short or args.reveal):
        print((ROOT / "case.json").read_text(), end="")
    else:
        raw = json.loads((DATA / "dense.json").read_text())
        if args.short:
            for i, row in enumerate((r for r in raw["trials"] if r["case"] == "short"), 1):
                print(
                    "round",
                    i,
                    "short batch median ms",
                    *(f"{m}={median(row[m]):.3f}" for m in ("eager", "graph")),
                )
        else:
            compare(json.loads((ROOT / "case.json").read_text())["alpha"], raw)
