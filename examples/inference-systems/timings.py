"""Summarize raw CUDA event samples. Recompute a read-once prediction without PyTorch."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import median, quantiles

from costs import MODELS, MIB, count

BASE = Path(__file__).parent / "results"


def samples(values):
    if len(values) == 1:
        return f"{values[0]:.2f} (n=1)"
    q1, mid, q3 = quantiles(values, method="inclusive")
    return f"{mid:.2f} [{q1:.2f}, {q3:.2f}]"


def cost(row):
    parts = [(h, q) for b, h, q in row["spec"] for _ in range(b)]
    return count(MODELS["q3"], parts, len(parts))


def read_bytes(model):
    return model["weight_read"] + model["history_read"]


def prediction(base, observed, ratio):
    pred = median(base) * ratio
    return f"predicted {pred:.2f} ms, error {100 * (pred / median(observed) - 1):+.1f}%"


def summary(path):
    header, *rows = map(json.loads, path.read_text(encoding="utf-8").splitlines())
    print(header["device"], "parameter MiB", header["parameter_bytes"] / MIB)
    print("milliseconds: median [P25, P75]")
    anchor = "d1x128"
    if "comparison" not in rows[0]:
        base = next((r for r in rows if r["key"] == anchor and "eager" in r), None)
        for r in rows:
            if "skipped" in r:
                print(r["key"], r["skipped"])
                continue
            assert r["verified"] and len(r["eager"]) == len(r["graph"])
            if base:
                ratio = read_bytes(cost(r)) / read_bytes(cost(base))
                for mode in ("eager", "graph"):
                    print(r["key"], mode, prediction(base[mode], r[mode], ratio))
            print(
                r["key"],
                "eager",
                samples(r["eager"]),
                "graph",
                samples(r["graph"]),
                "faster replays",
                sum(e > g for e, g in zip(r["eager"], r["graph"])),
                "/",
                len(r["graph"]),
            )
        return
    checks = rows.pop(0)["comparison"]
    print("max TV over comparison rows", max(x["tv"] for x in checks))
    by_key = defaultdict(list)
    reads = {}
    peak = {}
    for r in rows:
        key = r["key"]
        model = cost(r)
        assert r["kv_bytes"] == model["live_kv"]
        if "skipped" in r:
            print(key, "sweep", r["sweep"], r["skipped"], "free MiB", r["free"] / MIB)
            continue
        assert len(r["ms"]) == header["reps"]
        by_key[key].extend(r["ms"])
        peak[key] = max(peak.get(key, 0), r["peak"] - r["live"])
        if key.startswith("d") or key in ("skew", "two"):
            reads[key] = read_bytes(model)
    for key, values in by_key.items():
        print(
            key,
            "n",
            len(values),
            samples(values),
            "peak delta MiB",
            round(peak[key] / MIB, 3),
            end="",
        )
        if anchor in by_key and key in reads:
            print(" ", prediction(by_key[anchor], values, reads[key] / reads[anchor]))
        else:
            print()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("files", type=Path, nargs="*", default=[])
    for path in p.parse_args().files or [BASE / "qwen3.txt", BASE / "graph.txt"]:
        summary(path)
