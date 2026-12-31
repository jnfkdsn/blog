"""Audit rank 0 GPU intervals from a pinned public trace or the small derived summaries."""
from pathlib import Path
from collections import Counter
import argparse
import hashlib
import json

REV = "449602428a1b023acb8a505d4f34fef536535db6"
SHA = {"prefill":"1078dd96ba9d28e23ca0a5e50107024850cc7a9722ac4b0a4ca35d960738dc79",
       "decode":"6dd02bfb01ac2e0881f77003f8d8b20420c48d769df863e709623654e9ebfb62"}


def union(intervals):
    merged = []
    for a,b in sorted(intervals):
        if a == b:
            continue
        assert a < b
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a,b])
    return merged


def measure(g):
    return sum(b-a for a,b in union(g))


def intersect(x,y):
    return measure(x)+measure(y)-measure(x+y)


def analyze(root, name):
    path = root/(name+".json")
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest()==SHA[name]
    j = json.loads(raw)
    rank = j["distributedInfo"]["rank"]
    assert rank == 0
    events = sorted((e for e in j["traceEvents"] if e.get("cat")=="kernel" and e["ph"]=="X"),
                    key=lambda e:e["ts"])
    assert {e["args"]["device"] for e in events}=={0}
    start = events[0]["ts"]
    a, b, streams = [], [], Counter()
    phases = {"dispatch":[], "combine":[]}
    transpose, narrower = [], []
    for e in events:
        f = e["name"]
        lo = e["ts"]-start
        pair = [lo,lo+e["dur"]]
        if f.startswith(("void dpsk::ep::internode::dispatch","void dpsk::ep::internode::combine")):
            streams[str(e["args"]["stream"])] += 1
            a.append(pair)
            phases["dispatch" if "::dispatch" in f else "combine"].append(pair)
        elif not f.startswith(("void dpsk::ep::","nccl")) and "gemm" in f.lower():
            b.append(pair)
            (transpose if "grouped_gemm::cuda::utils::transpose" in f else narrower).append(pair)
    # The nearest named GEMM that starts after the first dispatch begins.
    first = phases["dispatch"][0]
    near = next(p for p in b if p[0]>=first[0])
    neighbors = [p for p in b if p[0] < first[1] and first[0] < p[1]]
    detail = {op:dict(events=len(group), covered_us=measure(group), with_gemm_us=intersect(group,b))
              for op,group in phases.items()}
    return dict(device=j["deviceProperties"][0]["name"], ranks=j["distributedInfo"]["world_size"],
                events=len(events), endpoints_by_stream=dict(streams), gemms=len(b),
                first=first, near=near, pair_us=intersect([first],[near]),
                ep_us=measure(a), gemm_us=measure(b), both_us=intersect(a,b),
                any_us=measure(a+b), phases=detail, first_gemms=neighbors,
                phase_overlap_us=intersect(phases["dispatch"], phases["combine"]),
                transposes=len(transpose), transpose_us=measure(transpose),
                narrower_us=measure(narrower), narrower_with_ep_us=intersect(narrower,a))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw", type=Path, help="directory containing the two pinned original JSON files")
    p.add_argument("--out", type=Path, help="write new summary, requires --raw")
    args = p.parse_args()
    if args.out and not args.raw:
        p.error("--out requires --raw")
    data = json.loads((Path(__file__).parent/"results/intervals.json").read_text()) if not args.out else {}
    for title in SHA:
        if args.out:
            data[title] = analyze(args.raw,title)
        elif args.raw:
            assert analyze(args.raw,title) == data[title]
        x = data[title]
        assert x["ep_us"]+x["gemm_us"]-x["any_us"] == x["both_us"]
        assert intersect([x["first"]],[x["near"]]) == x["pair_us"]
        d,c = x["phases"]["dispatch"],x["phases"]["combine"]
        # Check disjointness on these traces only, before summing intersections.
        assert x["phase_overlap_us"] == 0
        assert d["events"]+c["events"] == sum(x["endpoints_by_stream"].values())
        assert d["covered_us"]+c["covered_us"] == x["ep_us"]
        assert d["with_gemm_us"]+c["with_gemm_us"] == x["both_us"]
        assert x["narrower_us"]<=x["gemm_us"] and x["narrower_with_ep_us"]<=x["both_us"]
        print("GEMM within first dispatch (us)",intersect([x["first"]],x["first_gemms"]))
        print(title, x, "overlap/endpoint", x["both_us"]/x["ep_us"])
        print(f"https://raw.githubusercontent.com/deepseek-ai/profile-data/{REV}/{title}.json")
    if args.out:
        with args.out.open("x") as stream:
            json.dump(data,stream,indent=2)
            stream.write("\n")


if __name__ == "__main__":
    main()
