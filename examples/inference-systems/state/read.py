"""Recompute the chapter tables with only Python's standard library."""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median, mean

MIB = 1 << 20
ROOT = Path(__file__).resolve().parents[1] / "results/state"
METHODS = ("full", "two", "four", "select", "tail")


def heads(path, threshold):
    x = json.loads(path.read_text())
    for group in zip(*x["layer"].values(), strict=True):
        first = group[0]
        n, b = first["n"], first["bits"]
        assert all(t["per_layer"] == 2048*(n*(b/8+4/32)+2*(4096-n)) for t in group)
        def pool(key):
            return [v for t in group for v in t[key]]
        if first["name"] == "feature":
            print("fixed head: layer MiB, score range, TV, K-only, V-only, joint, within", threshold)
        print(first["name"], first["per_layer"]/MIB,
              *[round(median(pool(k)), 6) for k in ("spread", "tv", "key_only", "val_only", "joint")],
              sum(v <= threshold for v in pool("joint")), "/", len(pool("joint")))
    print("intervention layer (0-based), TV now and for the forced inputs, first altered cache layer")
    for t in x["pulse"]:
        print(t["layer"], t["tv"], next((i for i,d in enumerate(t["changed"]) if d), None))
    for m in ("select", "tail"):
        def all_heads(k):
            return [a for t in x["query"].values() for a in t[m][k]]
        mass = all_heads("mass")
        assert all(d <= eps+1e-9 and eps <= cap+1e-9 for d,eps,cap in
                   zip(all_heads("normalized"), mass, all_heads("certificate"), strict=True))
        print(m, "miss min/median/max; median certificate and error/(2R)",
              min(mass), median(mass), max(mass), median(all_heads("certificate")),
              median(all_heads("normalized")))


def storage(length, method):
    p = length - 1
    n = max(0, (p-128)//32*32)
    selected = (n+127)//128
    whole = (p+32)*4096
    if method in ("two", "four"):
        b = 2 if method == "two" else 4
        return int(28*(whole - n*2048*(2-b/8-4/32)))
    if method == "select":
        return 28*whole + 26*(n//16)*4096
    if method == "tail":
        return 28*whole - 26*(n-16*selected)*4096
    return 28*whole


def task(path):
    meta, *data = map(json.loads, path.read_text().splitlines())
    cases = json.loads(Path(__file__).with_name("cases.json").read_text())["sample"]
    print(meta["model"]["device"], "forced", meta["forced"])
    print("index length, scores", *METHODS)
    paired = []
    for sample, case in zip(data, cases[:len(data)], strict=True):
        i = sample["index"]
        assert (i, sample["length"]) == (case["index"], case["length"])
        if sample.get("skipped"):
            print(i, "skipped", sample["free"])
            continue
        log = {t["method"]: t for t in sample["results"]}
        assert set(log) == set(METHODS)
        for name, v in log.items():
            assert v["stored"] == storage(case["length"], name) <= v["allocated"]
            assert len(v["tv"]) == len(meta["forced"])+1
            assert v["targets"] == log["full"]["targets"]
            found = Counter(v["numbers"])
            grade = max(found[n] for n in v["targets"])/max(1, sum(found.values()))
            assert grade == v["score"]
        assert not any(log["full"]["tv"])
        print(i, case["length"], *[log[m]["score"] for m in METHODS])
        paired.append(log)
    if not paired:
        return
    print("paired", len(paired), "of", len(cases))
    print("method, avg score, losses, gains, changed sequences; medians:",
          "stored MiB, allocated MiB, first peak MiB, prefill/convert/first ms, ms/input, first TV, max TV per prompt")
    for m in METHODS:
        xs = [s[m] for s in paired]
        delta = [s[m]["score"]-s["full"]["score"] for s in paired]
        def med(k):
            return median(t[k] for t in xs)
        print(m, round(mean(t["score"] for t in xs), 4),
              sum(d < 0 for d in delta), sum(d > 0 for d in delta),
              sum(t["first_difference"] is not None for t in xs),
              *[round(med(k)/MIB, 3) for k in ("stored", "allocated", "first_peak")],
              *[round(med(k), 3) for k in ("prefill_ms", "convert_ms", "first_ms", "forced_ms")],
              *[f"{median(f(t['tv']) for t in xs):.4g}" for f in (lambda v: v[0], max)])


def exchange(path):
    e = json.loads(path.read_text())
    a, b = e["passage"]
    assert len({v["stored"] for v in e["variants"]}) == 1
    print("post-hoc sample", e["index"], "target passage", a, b, "suffix", e["suffix_start"])
    for v in e["variants"]:
        w, i = v["replaced"], v["taken_from"]
        assert i+w <= e["suffix_start"] <= a-w and b <= e["length"]
        print([i, i+w], v["numbers"], v["generated"], v["score"], v["stored"]/MIB, "MiB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--heads", type=Path, default=ROOT/"diagnose.json")
    parser.add_argument("--task", type=Path, default=ROOT/"retrieval.txt")
    parser.add_argument("--exchange", type=Path, default=ROOT/"exchange.json")
    parser.add_argument("--threshold", type=float, default=.1)
    opts = parser.parse_args()
    heads(opts.heads, opts.threshold)
    task(opts.task)
    exchange(opts.exchange)
