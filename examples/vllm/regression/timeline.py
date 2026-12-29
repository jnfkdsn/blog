"""Summarize Chrome events. Never count a GPU annotation as a device operation."""

import json
from collections import Counter, defaultdict
from pathlib import Path


def span(group, t):
    parts = []
    for e in sorted(group, key=lambda x: x["ts"]):
        a = e["ts"] - t
        b = a + e["dur"]
        if not parts or parts[-1][1] < a:
            parts.append([a, b])
        else:
            parts[-1][1] = max(parts[-1][1], b)
    longest = max(group, key=lambda e: e["dur"])
    return dict(
        events=len(group),
        begin=round(parts[0][0], 2),
        end=round(parts[-1][1], 2),
        active=round(sum(b - a for a, b in parts), 2),
        longest_us=round(longest["dur"], 2),
        longest=longest["name"][:155],
        streams=sorted({e["tid"] for e in group}),
        kinds=dict(Counter(e["cat"] for e in group)),
    )


def summarize(path):
    records = json.loads(Path(path).read_text())["traceEvents"]
    events = [e for e in records if e.get("ph") == "X"]
    marks = sorted(
        [
            e
            for e in events
            if e.get("cat") == "user_annotation" and e["name"].startswith("demo/")
        ],
        key=lambda e: e["ts"],
    )
    t = marks[0]["ts"]
    # Match GPU work to the innermost labelled host call by correlation, not overlap.
    stages = []
    counts = Counter()
    for m in marks:
        name = m["name"][5:]
        counts[name] += 1
        stages.append((name + str(counts[name]), m))
    launches = {}
    api = Counter()
    for e in events:
        if e.get("cat") not in ("cuda_runtime", "cuda_driver"):
            continue
        if e["name"].startswith(
            (
                "cudaLaunch",
                "cudaGraphLaunch",
                "cudaEventSynchronize",
                "cudaStreamSynchronize",
            )
        ):
            api[e["name"]] += 1
        tag = next(
            (
                key
                for key, m in reversed(stages)
                if m["tid"] == e["tid"] and m["ts"] <= e["ts"] < m["ts"] + m["dur"]
            ),
            "outside",
        )
        corr = e.get("args", {}).get("correlation")
        if corr is not None:
            launches[corr] = (tag, e["name"])
    groups = defaultdict(list)
    gpu = [e for e in events if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
    sources = defaultdict(Counter)
    for e in gpu:
        key, op = launches.get(e["args"].get("correlation"), ("unknown", "unlinked"))
        groups[key].append(e)
        sources[key][op] += 1
    return dict(
        host_us=[
            [k, round(m["ts"] - t, 2), round(m["ts"] - t + m["dur"], 2)]
            for k, m in stages
        ],
        api=dict(api),
        device=span(gpu, t),
        by_submission={
            k: dict(**span(v, t), source=dict(sources[k])) for k, v in groups.items()
        },
    )


if __name__ == "__main__":
    import sys

    print(json.dumps(summarize(sys.argv[1]), indent=2))
