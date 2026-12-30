"""Recompute local interval statistics from two immutable DeepSeek rank-0 traces."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

REV = "449602428a1b023acb8a505d4f34fef536535db6"
SHA = {
    "prefill": "1078dd96ba9d28e23ca0a5e50107024850cc7a9722ac4b0a4ca35d960738dc79",
    "decode": "6dd02bfb01ac2e0881f77003f8d8b20420c48d769df863e709623654e9ebfb62",
}


def label(name):
    if name.startswith(
        ("void dpsk::ep::internode::dispatch", "void dpsk::ep::internode::combine")
    ):
        return "ep"
    if name.startswith(("void dpsk::ep::", "nccl")):
        return "aux"
    return "mm" if "gemm" in name.lower() else "other"


def sweep(events):
    # Multiple streams can contribute to the same category. Count time once.
    changes = defaultdict(Counter)
    for a, b, kind, stream in events:
        changes[a][kind] += 1
        changes[b][kind] -= 1
    active, totals = Counter(), Counter()
    prev = min(changes)
    for t in sorted(changes):
        if active["ep"] and active["mm"]:
            totals["both"] += t - prev
        if active.total():
            totals["any"] += t - prev
        for k in ["ep", "mm"]:
            if active[k]:
                totals[k] += t - prev
        active.update(changes[t])
        prev = t
    assert not any(active.values())
    return totals


def analyze(root, name):
    raw = (root / (name + ".json")).read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA[name]:
        raise ValueError(f"{name}.json differs from {REV}")
    data = json.loads(raw)
    assert data["distributedInfo"]["rank"] == 0
    events = []
    selected = {"ep": [], "mm": []}
    for e in data["traceEvents"]:
        if e.get("cat") != "kernel" or e.get("ph") != "X":
            continue
        assert e["args"]["device"] == 0
        a = e["ts"]
        kind = label(e["name"])
        events.append((a, a + e["dur"], kind, e["args"]["stream"]))
        if kind in selected:
            selected[kind].append(e)
    # File order does not imply chronology.
    first = min(a for a, _, kind, _ in events if kind == "ep")
    window = 4652 if name == "prefill" else 121
    sample = [
        [a - first, b - first, kind, stream]
        for a, b, kind, stream in sorted(events)
        if first <= a <= first + window and kind in ("ep", "mm")
    ]

    # Inspect intersecting pairs without adding their lengths. In particular,
    # see whether an apparent intersection comes from the same stream.
    def describe(e):
        a = e["ts"] - first
        return [
            a,
            a + e["dur"],
            e["args"]["context"],
            e["args"]["stream"],
            e["args"]["correlation"],
        ]

    pairs = Counter()
    same = []
    for e in selected["ep"]:
        for g in selected["mm"]:
            if max(e["ts"], g["ts"]) < min(e["ts"] + e["dur"], g["ts"] + g["dur"]):
                if all(e["args"][k] == g["args"][k] for k in ("context", "stream")):
                    pairs["same_stream"] += 1
                    same.append([describe(e), describe(g)])
                else:
                    pairs["other_stream"] += 1
    return dict(
        overlapping_pairs=dict(
            same_stream=pairs["same_stream"], other_stream=pairs["other_stream"]
        ),
        same_stream_detail=same,
        sha256=SHA[name],
        ranks=data["distributedInfo"]["world_size"],
        device=data["deviceProperties"][0]["name"],
        kernels=len(events),
        endpoint_count=sum(k == "ep" for _, _, k, _ in events),
        us=sweep(events),
        first_ep_us=first,
        sample=sample,
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path, help="contains prefill.json and decode.json")
    args = p.parse_args()
    print(json.dumps({k: analyze(args.directory, k) for k in SHA}, indent=2))
