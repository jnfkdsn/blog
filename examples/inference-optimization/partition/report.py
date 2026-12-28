"""Read fixed records and recompute decisions. No torch import."""
import argparse
import json
from pathlib import Path
from statistics import median,quantiles
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import plan

base = Path(__file__).resolve().parents[1]/"results"/"partition"


def read(name):
    return json.loads((base/(name+".json")).read_text())


def dump(v):
    print(json.dumps(v,indent=2,ensure_ascii=False).replace("\\n","\n"))


def extra(code,files):
    if code:
        for f in files:
            print((base/(f+".txt")).read_text())


def chapter(n,code):
    print("----",n)
    if n==8:
        v = read("cuts")["data"]
        assert v["whole"]["input"]==v["split"]["input"]
        for k,a in v.items():
            print(k,a["deliveries"],len(a["parts"]),len(a["kernels"]),a["vs_whole"])
        if code:
            print(v["split"]["input"],v["split"]["orchestration"],sep="\n")
        dump(read("replay")["data"])
        for key in ("replay_us","packed_us"):
            table,rows = plan.chain_check(read("chain")["data"][key])
            print(key,"best",table[-1])
            t = read("chain")["data"][key]
            sums = [sum(row) for row in zip(t["01"],t["12"],t["23"],t["34"],strict=True)]
            print("median of 4-segment sums",round(median(sums),3),
                  "rounds over assembly",sum(a>b for a,b in zip(sums,t["01234"])),
                  "014 faster than 04",sum(a<b for a,b in zip(t["014"],t["04"])))
            for k,(predict,actual) in rows.items():
                print(k,round(predict,3),round(actual,3))
    if n==9:
        for k,v in read("cuts")["data"].items():
            print(k,v["max_abs"])
            dump(v["kernels"])
            if code:
                dump(v["parts"])
        other = read("recut")["data"]
        for arm, v in read("cuts")["data"].items():
            assert v["parts"] == other[arm]["parts"] and v["input"] == other[arm]["input"]
            print(arm, "grid", [x["grid"] for x in v["kernels"]],
                  "second run", [x["grid"] for x in other[arm]["kernels"]])
        u = read("update")["data"]
        for r in u["results"]:
            print(r["order"],r["names"],r["snapshot"],r["alias"],r.get("discard",""))
        if code:
            dump(u)
        extra(code,["ir","loops","layout"])
    if n==10:
        a = read("choices")["data"]
        for k in ("stock","mixed","template"):
            v = a[k]
            print(k,v["intervention"],list(map(len,v["offered"])),v["max_abs"])
            dump(v if code else v["kernels"])
        f = read("flash")
        print("backends",len(f["data"]["parts"]))
        if code:
            dump(f["data"]["parts"])
        for e in f["data"]["events"]:
            b = e["b"]
            print(b,e["counts"],plan.splits(b,2177,f["env"]["sms"]),e["error"])
            dump(e["kernels"])
        print("vLLM CPU reorder and split (skipped_reorder violates the precondition)")
        dump(read("groups"))
        extra(code,["selection","loops"])
    if n==11:
        for p in read("cold"):
            print(p["tag"],p["process_ms"],p["setup_ms"],p["reduction"])
            for x in p["calls"]:
                print(x["n"],x["elapsed_ms"],x["backend_ms"],x["delta"])
        print("mean,p99,max",plan.queue({0:20}),plan.queue({99:20}))
        extra(code,["keys"])
    if n==12:
        plan.synthetic()
        models = plan.fit(read("padding")["data"])
        for k in ["padding","repeat"]:
            d = read(k)["data"]
            for x in d["samples"]:
                assert x["next_equal"] and x["independent_scratch"]
                print(k,x["length"],x["between"],end=" ")
                for method in ["eager","replay","append"]:
                    diff = plan.paired(x,method)
                    assert len(diff)==32
                    print(method,*[round(v,3) for v in quantiles(diff,method="inclusive")],end=" ")
                print()
                if code:
                    dump(x["kernels"])
                    dump(x["errors"])
            plan.evaluate(models,d)
            row = next(s for s in d["samples"] if s["length"] == 2177)
            print(k, "H=2177, 100 uses, setup 5000 us")
            for name in ("replay", "append"):
                stats = plan.savings(row, name)
                print(name, {key: round(v, 3) for key,v in stats.items()})
                if code:
                    for i, (a, b) in enumerate(row["timings_us"][name], 1):
                        print(i, "seven, eight, diff (us)", round(a,3), round(b,3), round(b-a,3))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chapter",type=int,choices=range(8,13),nargs="?")
    parser.add_argument("--code",action="store_true")
    args = parser.parse_args()
    for i in ([args.chapter] if args.chapter else range(8,13)):
        chapter(i,args.code)
