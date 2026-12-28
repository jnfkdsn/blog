"""Compact a Kineto trace, retaining the launch-to-device correspondence."""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


def summarize(path):
    events = json.loads(path.read_text())["traceEvents"]
    regions = sorted(
        [
            e
            for e in events
            if e.get("cat") == "user_annotation" and e["name"].startswith("course/")
        ],
        key=lambda e: e["dur"],
    )
    base = min(e["ts"] for e in events if e.get("cat") == "cpu_op")

    def owner(e):
        for r in regions:
            if r["tid"] == e["tid"] and r["ts"] <= e["ts"] < r["ts"] + r["dur"]:
                return r["name"].split("/")[1]
        return "other"

    launch = {}
    by = defaultdict(Counter)
    for e in events:
        if e.get("cat") not in ("cuda_runtime", "cuda_driver"):
            continue
        n = e["name"]
        k = e["args"].get("correlation")
        if k is None:
            continue
        if "Launch" in n or "Memcpy" in n or "Memset" in n:
            assert k not in launch
            launch[k] = e
            by[owner(e)][n] += 1
    seen = Counter()
    total = Counter()
    examples = []
    first = Counter()
    streams = set()
    active = []
    grids = {}
    for e in sorted(
        (e for e in events if e.get("cat") in {"kernel", "gpu_memcpy", "gpu_memset"}),
        key=lambda e: e["ts"],
    ):
        args = e["args"]
        k = args["correlation"]
        active.append((e["ts"], e["ts"] + e["dur"], k, args["stream"]))
        if k not in launch:
            total["unknown"] += 1
            continue
        host = launch[k]
        tag = owner(host)
        api = host["name"]
        cat = e["cat"]
        group = tag, cat, api
        seen[group] += 1
        by[tag][cat] += 1
        total[cat] += 1
        if cat == "kernel" and api == "cudaGraphLaunch":
            total["from_graph"] += 1
            first[k] += 1
        name = e["name"]
        if cat == "kernel":
            streams.add(args["stream"])
            if "splitKreduce_kernel" in name:
                total["splitK"] += 1
            for text in ("embedding_mean", "reshape_and_cache", "flash_fwd", "splitKreduce_kernel"):
                if text in name:
                    grids.setdefault(text, []).append(args["grid"])
        if "reshape_and_cache" in name:
            total["cache"] += 1
        if "flash_fwd" in name:
            total["flash"] += 1
        if seen[group] <= 2 or ("cudaGraphLaunch" == api and len(first) <= 2) or (tag == "vocab"):
            examples.append(
                [
                    tag,
                    k,
                    api,
                    round(host["ts"] - base, 3),
                    round(e["ts"] - base, 3),
                    args.get("stream"),
                    args.get("grid"),
                    name[:110],
                ]
            )
    timeline = {}
    if len(set(a[3] for a in active)) == 1:
        spans = []
        a = active[0]
        for b in active[1:]:
            if b[0] > a[1]:
                spans.append((b[0] - a[1], a, b))
            if b[1] > a[1]:
                a = b
        if spans:
            gap, a, b = max(spans)
            timeline = dict(
                span=max(a[1] for a in active) - active[0][0],
                idle=sum(v for v, _, _ in spans),
                longest=gap,
                next_api=launch[b[2]]["name"],
                region=owner(launch[b[2]]),
                submitted_after=launch[b[2]]["ts"] - a[1],
            )
    return dict(
        timeline_us=timeline,
        streams=sorted(streams),
        grids=grids,
        total=total,
        regions=by,
        graph_sizes=list(first.values()),
        columns="region correlation api cpu_us device_us stream grid activity",
        sample=examples,
    )


if __name__ == "__main__":
    root = Path(sys.argv[1])
    result = {p.stem: summarize(p) for p in sorted(root.glob("*.trace"))}
    assert result
    (root / "trace.json").write_text(json.dumps(result, allow_nan=False, ensure_ascii=False) + "\n")
