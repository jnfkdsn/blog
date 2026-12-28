"""Read-only replay notebook, Python 3.10+. Run without CUDA or a model."""
import argparse
from math import isfinite
from itertools import accumulate
import json
from pathlib import Path
from statistics import median, mean

def read(name):
    return json.loads((root / (name + ".json")).read_text())


def ceil(a,b):
    return (a+b-1)//b


def reconstruct(rows, lengths, slots=6, chunk=None):
    """Only two requests, four queries, causal FA2, 16:8 heads, one Q tile per request."""
    if len(rows)!=2 or sum(rows)!=4 or min(rows)<1 or len(lengths)!=2:
        raise ValueError("expected two nonempty requests, four rows")
    if any(q>n for q,n in zip(rows,lengths)):
        raise ValueError("queries must be part of the supplied history")
    pages = [ceil(n,16) for n in lengths]
    scores = [q*n-q*(q-1)//2 for q,n in zip(rows,lengths)]
    def needed(c):
        return sum(ceil(n,c) for n in pages)
    # Exhaust the chunk sizes instead of reproducing the binary search.
    if chunk is None:
        chunk = next(c for c in range(8,max(8,*pages)+1) if needed(c)<=slots)
    if chunk <= 0 or needed(chunk)>slots:
        raise ValueError("task capacity exceeded")
    splits = [ceil(n,chunk) for n in pages]
    merge = [0]
    owner, tile = [],[]
    for j,(q,k) in enumerate(zip(rows,splits)):
        owner.extend([j]*k)
        tile.extend(range(k))
        for _ in range(q):
            merge.append(merge[-1]+k)
    req = list(accumulate((q*k for q,k in zip(rows,splits)),initial=0))
    return dict(chunk=16*chunk,request=owner,tile=tile,qtile=[0]*len(tile),
                merge=merge,partial=req,mask=[i<len(tile) for i in range(slots)]),scores


def attention():
    raw = read("schedule")
    m = raw["data"]
    slots=max(2,raw["env"]["sms"]*2//8)
    assert m["rejected"] and m["plans"]["A"]["vector"][0]==slots
    vectors = []
    for k,record in m["plans"].items():
        plan, workload = reconstruct(record["rows"], record["lengths"], slots=slots)
        assert all(plan[a]==record[a] for a in plan)
        vectors.append(record["vector"])
        print(k,"pairs",sum(workload),"chunk pages",plan['chunk']//16,
              "work",list(zip(plan["request"],plan["tile"])),
              "by request",plan["partial"],"merge",plan["merge"])
    assert all(t==vectors[0] for t in vectors)
    print("same descriptor", vectors[0], "workspace bytes",m['workspace_bytes'])
    for k,e in m['checks'].items():
        print(k,"peak",e['peak'],"cast only",e['cast'],"max abs",e['errors'],"ln error",e['lse_error'])
        if e['trace']:
            print("  grids",[a["grid"] for a in e['trace']['kernels']])
            assert e['trace']['runtime'].count('cudaGraphLaunch')==1
    assert m["checks"]["moved"]["errors"]==m["checks"]["B"]["errors"]
    assert m["checks"]["back"]["errors"]==m["checks"]["A"]["errors"]
    assert max(m["checks"]["stale"]["errors"])>.05
    try:
        reconstruct((3,1),(1025,3073),slots=slots,chunk=m["refusal_pages"])
    except ValueError as e:
        print(m["refusal_pages"],"pages:",e)
    else:
        raise AssertionError("expected refusal")


def bindings():
    b=read("binding")
    assert sorted(b["edges"])==[[0,1],[0,2],[1,3],[2,3]]
    print("edges", b["edges"])
    def f(x,k):
        return x*k+3+(x*k)**2
    assert b["values"]==[-91,-91,f(2,2),f(2,2),f(4,2),f(5,3),f(4,2),f(5,3)]
    print("capture, upload, launch, rebind, overwrite, update, template again, rejected",b["values"])
    print("invalid capture",read("unsafe")["data"])
    r=read("modes")["data"]
    print("before refresh",r["stale"],"only hidden",r["wrong_pick"])


def modes():
    dispatch=read("dispatch")
    for c in dispatch["cases"]:
        n,u,lora=c["key"]
        tests=[("FULL",[n,u,lora]),("FULL",[n,False,lora]),("PIECEWISE",[n,False,lora])]
        chosen=next(((m,k) for m,k in tests if c["ready"] and not (m=="FULL" and c["cascade"])
                     and k in dispatch["keys"][m]),("NONE",None))
        assert chosen==(c["mode"],c["used"])
        print(c["key"],"ready",c["ready"],"cascade",c["cascade"],"->",*chosen)
    for run in ("modes","repeat"):
        r=read(run)["data"]
        assert r["aligned"]
        for name,batch in r["checks"].items():
            assert batch["compiled"]==batch["both"]
            assert batch["eager"]==batch["graph"]==batch["pieces"]
            print(run,name,"compiled TV",[q["tv"] for q in batch["compiled"]])
        for window in ("static","switching","partial"):
            block=r[window]
            d=block["values"]
            traces=r["prefix" if window=="partial" else "traces"]
            print(window,"calls per group",block["calls"])
            for name, pairs in d.items():
                t=traces[name]
                a,b=zip(*pairs)
                print(name,"graph launches",t["runtime"].count("cudaGraphLaunch"),
                      "kernel count",len(t["kernels"]),"GPU, host us",round(median(a),3),round(median(b),3))
                if args.code:
                    print(t["runtime"],t["driver"])
                    for kernel in t["kernels"]:
                        print(kernel["name"],kernel["grid"],kernel["block"])
            def col(name):
                return [x for x,_ in d[name]]
            def contrast(a,b):
                return [x-y for x,y in zip(col(a),col(b),strict=True)]
            e,c=contrast("eager","graph"),contrast("compiled","both")
            effects=[("E-G",e),("C-CG",c),("E-C",contrast("eager","compiled")),
                     ("G-CG",contrast("graph","both")),
                     ("interaction",[x-y for x,y in zip(e,c,strict=True)])]
            if "pieces" in d:
                effects.extend([("E-pieces",contrast("eager","pieces")),
                                ("pieces-G",contrast("pieces","graph"))])
            for clock, label in enumerate(("event", "wall")):
                wins = sum(all(pair[clock] < series[i][clock] for k, series in d.items() if k != "graph")
                           for i, pair in enumerate(d["graph"]))
                print(label, "graph strictly fastest", wins, "/", len(d["graph"]))
            for label,values in effects:
                if args.code:
                    print(label,"paired us",[round(v,3) for v in values])
                print(label,"median",round(median(values),3),"mean",round(mean(values),3),
                      "positive",sum(x>0 for x in values),"/",len(values))


    for name in ("control", "control2"):
        if args.dir and not (root / f"{name}.json").exists():
            continue
        r = read(name)["data"]
        assert r["storage"] == {k: n * 151936 * 2 for k, n in
                                (("graph", 2), ("compiled2", 2), ("compiled8", 8))}
        assert len(r["compiled_diff"]) == len(r["projection_changed"]) == 2
        for batch in r["compiled_diff"]:
            assert len(batch) == 2
            for row in batch:
                assert 0 <= row["changed"] <= 151936 and 0 <= row["tv"] <= 1
                assert (row["changed"] == 0) == (row["linf"] == 0)
                if row["changed"] == 0:
                    assert row["tv"] == 0 and row["top"][0] == row["top"][1]
        changed = r["projection_changed"]
        assert all(0 <= n <= 2 * 151936 for n in changed)
        print(name, "projection changed", changed, "compiled differences", r["compiled_diff"])
        if any(changed) or any(v["changed"] for batch in r["compiled_diff"] for v in batch):
            assert args.dir, "published row-padding comparison requires identical valid outputs"
            print("WARNING: valid outputs differ. This run is not an equal-output comparison.")
        else:
            print("Both batches match elementwise.")
        for window, pairs in [
            ("tail", [("graph","compiled2"), ("graph","compiled8"), ("compiled8","compiled2")]),
            ("projection", [("mm8","mm2")]),
        ]:
            samples = r[window]["values"]
            assert set(samples) == {n for pair in pairs for n in pair}
            assert r[window]["calls"] == 32
            for variant, times in samples.items():
                t = r["traces"][variant]
                assert len(times) == 30 and all(len(pair) == 2 for pair in times)
                assert all(isfinite(x) and x > 0 for pair in times for x in pair)
                assert t["runtime"].count("cudaGraphLaunch") == 1 and t["kernels"]
            for left, right in pairs:
                values = [a[0] - b[0] for a,b in zip(samples[left], samples[right], strict=True)]
                print(window, left, "-", right, "paired event us", round(median(values),3),
                      "positive", sum(v>0 for v in values), "/", len(values))


def pools():
    for name in ("storage", "fresh"):
        if args.dir and not (root / f"{name}.json").exists():
            continue
        measured = read(name)["data"]["measurements"]
        assert set(measured) == {"graph", "both"}
        for k, obs in measured.items():
            out, view, copy = (obs[i] for i in ("output", "first", "snapshot"))
            assert out["shape"] == [2, 151936] and view["shape"] == copy["shape"] == [151936]
            assert out["visible"] == 607744 and out["storage"] == view["storage"] >= 607744
            assert view["visible"] == copy["visible"] == copy["storage"] == 303872
            if not args.dir:
                rows = 8 if k == "both" and name == "storage" else 2
                assert out["storage"] == rows * 303872
            print(name, k, "visible / storage bytes", out["visible"], out["storage"],
                  "first row changed", obs["changed"])
    print("real vocabulary",read("modes")["data"]["output"])
    for kind,state in read("pools")["data"].items():
        print(kind,"same temporary address",state["same_temp"],state["readings"])
        for label in ("first","second","outputs","last_view","released","trimmed"):
            segments=state[label]
            blocks=[(k,n) for seg in segments for k,n,_ in seg]
            active=sum(n for k,n in blocks if k!="inactive")
            total=sum(n for _,n in blocks)
            largest=max((n for k,n in blocks if k=="inactive"),default=0)
            print(label,"segments",len(segments),"reserved, active, largest inactive MiB",
                  *[n/2**20 for n in (total,active,largest)])
            if args.code:
                print(segments)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chapter",type=int,nargs="?",choices=range(13,17))
    parser.add_argument("--code",action="store_true")
    parser.add_argument("--dir",type=Path,help="read local measurements, reporting numerical differences")
    args=parser.parse_args()
    root=args.dir or Path(__file__).resolve().parents[1]/"results/graphs"
    if not __debug__:
        parser.error("checks require running without -O")
    for n,task in enumerate((attention,bindings,modes,pools),13):
        if args.chapter in (None,n):
            print("----",n)
            task()
