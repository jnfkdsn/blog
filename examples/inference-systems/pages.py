"""CPU experiments for chapters 8–12. No tensors or inference server required."""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median

from engine.pages import Pool, descriptor, reuse
from engine.reduction import partial, merge, result


def mapping():
    pool = Pool(5, 2, [3, 0, 1, 2, 4])
    data = [[None] * pool.width for _ in pool.refs]

    def copy(src, dst, n):
        data[dst][:n] = data[src][:n]

    def read(t):
        return [data[p][s] for p, s in (t.locate(i, 2) for i in range(t.length))]

    for owner, ids in [("B", [6, 2, 7, 1, 3]), ("C", [9, 4])]:
        pool.open(owner)
        t = pool.reserve(owner, len(ids), copy)
        for i, token in enumerate(ids):
            p, s = t.locate(i, 2)
            data[p][s] = token
        pool.finish(owner, t)
    before = pool.current("B")
    print("rows/pages/indices/last", descriptor([before, pool.current("C")], [3, 2], 2))
    saved = read(before)
    src, dst = pool.move("B", 1, copy)
    data[src][:] = [None, None]
    after = pool.current("B")
    assert read(after) == saved
    print("moved", src, "to", dst, "table", after.pages, "values", read(after))
    a = partial([1000, 1000], [[1], [3]])
    b = partial([1001], [[8]])
    print("states", a, b, "merged", merge(a, b), "answer", result(merge(a, b)))


def device(root):
    header, *rows = map(json.loads, (root / "paged.txt").read_text().splitlines())
    print(header["device"], "FlashInfer", header["flashinfer"])
    for r in rows:
        if "skipped" in r:
            print(r["key"], r["skipped"])
            continue
        assert r["move_exact"] and len(r["forward_ms"]["direct"]) == header["reps"]
        print(r["key"], "median ms")
        for key in ("layer_ms", "forward_ms"):
            print(key, {k: round(median(v), 4) for k, v in r[key].items()})
        print("plan", round(median(r["plan_wall_ms"]), 4), "next TV", r["followup_tv"])
    _, pref, fork = map(json.loads, (root / "prefix.txt").read_text().splitlines())
    for case in pref["cases"]:
        common, pages, used = reuse(pref["original"], case["ids"], 16)
        assert (common, pages, used) == (case["common"], case["matching"], case["kept"])
        print(
            case["key"],
            "common",
            common,
            "pages",
            pages,
            "new",
            len(case["ids"]) - used,
            {k: round(median(v), 3) for k, v in case["append_wall_ms"].items()},
        )
    for r in fork["records"]:
        print(
            r["order"],
            "copies",
            r["copies"],
            "TV after overwrite",
            {k: v["bad_tv"] for k, v in r["results"].items()},
        )


def replace(trace, policy):
    # Two GPU slots. The same four independent, equally sized host entries exist in every run.
    misses = dict(A=8, B=3, C=6, D=4)
    cache, seen, log = {}, Counter(), []
    total = 0
    for i, key in enumerate(trace):
        seen[key] += 1
        if key in cache:
            cache[key] = i
            log.append(key)
            continue
        log.append("-")
        total += misses[key]
        if policy == "twice" and seen[key] < 2:
            continue
        if len(cache) == 2:

            def rank(item):
                priority = (
                    seen[item]
                    if policy == "lfu"
                    else misses[item]
                    if policy == "cost"
                    else 0
                )
                return priority, cache[item]

            del cache[min(cache, key=rank)]
        cache[key] = i
    return "".join(log), total


def restore(lead):
    # A free compute lane for other work, one serial transfer lane and a reserved destination.
    # The request needs the restored state at t=lead. Times are illustrative, in ms.
    ready = 4 + 0.5 + 1000 * 8 / 4000 + 1.5
    return dict(
        restore_ready=ready,
        wait=max(0, ready - lead),
        recompute=5,
        evict_and_refill=max(0, ready - lead) + 5,
    )


def late():
    pool = Pool(1, 16)
    pool.open("destination")
    draft = pool.reserve("destination", 16, None)
    # Cancel the request, but the incoming copy has not completed yet.
    pool.open("next")
    try:
        pool.reserve("next", 1, None)
    except MemoryError:
        print("cancelled, copy still in flight: free", pool.free())
    else:
        raise AssertionError("reused an in-flight destination")
    # Device reports completion. Discard the data instead of publishing it.
    pool.finish("destination", draft, abort=True)
    pool.drop("destination")
    current = pool.reserve("next", 1, None)
    pool.finish("next", current)
    print("copy finished, next owns", pool.current("next").pages)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=Path(__file__).parent / "results")
    p.add_argument("--trace", default="ABABCDABAB")
    p.add_argument("--lead", type=float, default=6)
    a = p.parse_args()
    if not a.trace or set(a.trace) - set("ABCD") or not 0 <= a.lead < float("inf"):
        p.error("use A/B/C/D and nonnegative finite lead time")
    mapping()
    device(a.results)
    for name in ("lru", "lfu", "cost", "twice"):
        print(name, *replace(a.trace, name))
    print("ms", restore(a.lead))
    late()
