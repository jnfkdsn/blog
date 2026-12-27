"""CPU replay of the published data. No GPU packages required. All times in us."""
import argparse
import json
from math import ceil, exp
from pathlib import Path
from statistics import median
import struct
from forecast import predict, choose, native


def plus(a,b):
    return struct.unpack("f",struct.pack("f",a+b))[0]


def trees():
    x = 2**24
    left = plus(plus(plus(x,1),-x),1)
    pair = plus(plus(x,1),plus(-x,1))
    cancel = plus(plus(x,-x),plus(1,1))
    assert (left,pair,cancel)==(1,1,2)
    print("fp32 sequential, pairs, cancellation first",left,pair,cancel)


def specialization(folder):
    dump = folder/"loops.txt"
    if not dump.is_file():
        print("No local loops.txt. Replaying the bundled SM89 instruction excerpt only.")
        dump = Path(__file__).with_name("results")/"loops.txt"
    src = dump.read_text()
    assert src.count("FADD ")==38 and src.count("SHFL.BFLY")==7
    assert src.count("ld.global.v4.b32")==8 and src.count("HMMA.16816.F32.BF16")==33
    x = [2**24,1,-2**24,1]*1024
    sums = []
    for lane in range(128):
        seq = [x[4*lane+512*j+i] for j in range(8) for i in range(4)]
        v = seq[0]
        for y in seq[1:]:
            v = plus(v,y)
        sums.append(v)
    assert sums==[1]*128
    for n in (32,4):
        for stride in ([16,8,4,2,1] if n==32 else [2,1]):
            sums = [plus(x,sums[i^stride]) for i,x in enumerate(sums)]
        sums = sums[::n]
    assert sums==[128]
    print("SM89 second pass",sums[0],"path depth",31+5+2)


def instructions(lengths,width):
    # For one query per request, every history segment uses whole 64-position tiles.
    rounds = 0
    for n in lengths:
        span = width*16 if width else n
        rounds += sum(ceil(min(span,n-t)/64) for t in range(0,n,span))
    return rounds*8*4*33


def paired(r):
    a,b = (r["us"][s] for s in ("native","trial"))
    diff = [x-y for x,y in zip(a,b,strict=True)]
    print("  ",*(round(median(x),3) for x in (a,b,diff)),sum(d>0 for d in diff),"/",len(diff))
    if "first" in r:
        for start in ("native","trial"):
            sample = [d for k,d in zip(r["first"],diff,strict=True) if k==start]
            if sample:
                print("    first",start,"pairs",len(sample),"median saved",round(median(sample),3))


def pipeline(n,latency,interval,consumer,depth):
    ready,done = [],[]
    for i in range(n):
        start = max(i and ready[-1]-latency+interval, done[i-depth] if i>=depth else 0)
        ready.append(start+latency)
        done.append(max(ready[-1], done[-1] if done else 0)+consumer)
    return done


def check_outputs(name, capture):
    rows = capture["rows"]
    hold = name == "holdout"
    assert set(rows) == (set(predict()) if hold else {"57","169","300","321"})
    if hold:
        assert capture["prediction"] == predict()
    all_errors = []
    for shape, case in rows.items():
        tests = case["checks"]
        labels = ("native","trial") if hold else ("auto","trial","force")
        assert set(tests) == set(labels)
        lengths = predict()[shape]["lengths"] if hold else case["lengths"]
        pages = [ceil(n/16) for n in lengths]
        if not hold:
            assert sum(pages)==338 and sum(lengths)==5355 and max(pages)==int(shape)
        for k in labels:
            run = tests[k]
            w = native(pages)
            if k=="trial":
                w = choose(pages) or w
            elif k=="force":
                w = 54
            assert run["width"]==w and run["tasks"]==sum(ceil(n/w) if w else 1 for n in pages)
            assert len(run["rows"])==len(lengths)
            for e in run["rows"]:
                assert e["run_bits"]==e["replay_bits"]==0
                assert 0<=e["run"]==e["replay"]==e["y"]<.005 and 0<=e["ln"]<.01
                all_errors.append(e)
        print(name,shape,"verified capture us",*(round(median(case["us"][k]),2) for k in labels))
    print(name,len(all_errors),"request/plan pairs, max errors",
          {k:max(e[k] for e in all_errors) for k in ("run","replay","y","ln")})


def run(folder,factor):
    def load(k):
        return json.loads((folder/(k+".json")).read_text())
    trees()
    specialization(folder)
    t = load("trees")
    for k,h in t["hist"].items():
        assert sum(h.values())==256
        print(k,len(h),"values, us",median(t["us"][k]))
    data = load("sweep")
    lens = [3073,1025,256,4609]
    for r in data["batch"]:
        w = r["mode"]
        p = [ceil(lens[i]/16) for i in r["ids"]]
        width = native(p) if w=="auto" else (None if w=="whole" else w)
        assert width==r["width"] and r["segments"]==ceil(p[r["ids"].index(0)]/(width or max(p)))
        if w=="auto":
            print("batch",r["ids"],width,r["segments"],r["dy"],r["dz"])
    for k in ("localize","successor"):
        r = load(k)
        for mode in ("first","second"):
            for pair,d in r[mode].items():
                where = [next((i for i,v in enumerate(d["layer"]) if v[p]),None)
                         for p in ("q","k","v","out")]
                p = d["distance"]["peaks"]
                assert abs(p[1][0]/p[1][1]-exp(p[2][0]-p[2][1]))<1e-8*max(1,p[1][0]/p[1][1])
                print(k,pair,where,"TV",d["distance"]["tv"][0])
        if k=="localize":
            print("single layer TV > .01",[i for i,d in enumerate(r["one_layer_only"]) if d["tv"][0]>.01])
    rates = load("rates")
    cal = rates["calibration"]
    dram = (256<<20)/median(cal["copy128"])
    near = (8<<20)/median(cal["copy4"])
    gemm = 2*2048**3/median(cal["bf16"])
    print("copy GB/s, GEMM TFLOP/s",dram/1000,near/1000,gemm/1e6)
    for case in ("traffic","banks"):
        record = load(case)
        for key,row in record["counts"].items():
            calls = record["calls"]
            n,path = key.split("-")
            n = int(n)
            ctas = row["sm__ctas_launched.sum"]/calls
            assert ctas==(48 if path in ("auto","native") else 184)
            lengths = [n]+[33]*5 if case=="traffic" else predict()["middle"]["lengths"]
            width = ceil(ceil(max(lengths)/16)/6) if path in ("six","trial") else None
            assert instructions(lengths,width)==row["sm__inst_executed_pipe_tensor.sum"]/calls
            rd,wr = (row["dram__bytes_"+d+".sum"]/calls for d in ("read","write"))
            l2 = [32*row["lts__t_sectors_op_"+d+".sum"]/calls for d in ("read","write")]
            print(case,key,"DRAM R/W, L2 R/W MiB",*(round(x/2**20,4) for x in (rd,wr,*l2)))
            if case=="traffic":
                useful = 4*128*16*(n+5*33)
                demand = [(rd+wr)/(dram*factor),sum(l2)/near,useful/gemm]
                print("  model us",*(round(x,3) for x in demand),
                      "observed",median(rates["rows"][str(n)]["us"][path]))
    g = load("window")
    for key,c in g["counts"].items():
        totals = [c["dram__bytes_"+d+".sum"]/g["calls"] for d in ("read","write")]
        assert instructions([6145]+[33]*5,65 if key=="six" else None)==c["sm__inst_executed_pipe_tensor.sum"]/g["calls"]
        assert c["sm__ctas_launched.sum"]/g["calls"]==(48 if key=="auto" else 184)
        print("graph 6145",key,"DRAM R/W MiB",*[round(x/2**20,4) for x in totals],
              "model us",sum(totals)/(dram*factor),"observed",median(load("repeat6145")["us"][key]))
    print("pipeline",*[pipeline(6,300,80,120,d) for d in (1,2,3,4)])
    for name in ("holdout","balance"):
        # The first timing series predates the direct check of run().
        # Current captures contain their own checks alongside the measurements.
        data = load(name)
        if "checks" not in next(iter(data["rows"].values())):
            if folder.resolve()!=Path(__file__).with_name("results").resolve():
                raise ValueError(f"rerun {name}.py to capture the timed outputs")
            data = load(name+"_recheck")
        check_outputs(name, data)
    if (folder/"countercheck.json").is_file():
        ctrl = load("countercheck")
        swapped, err = ctrl["swapped"], ctrl["errors"]
        assert ctrl["clean"]["tasks"]==9 and len(swapped)==6
        assert min(swapped[:2])>.005 and max(swapped[2:])<.005
        assert ctrl["replay_row"]==1 and err["run_bits"]==0 and err["replay_bits"]==1
        assert err["run"]==err["y"]<.005<err["replay"]
        print("wrong page errors",swapped[:2],"bad graph row",ctrl["replay_row"],err["replay"])
    for n,r in load("balance")["rows"].items():
        pages = [ceil(t/16) for t in r["lengths"]]
        assert sum(pages)==338 and sum(r["lengths"])==5355 and choose(pages)==r["width"]
        print("balance",n,*(median(r["us"][k]) for k in ("auto","trial","force")))
    held = load("holdout")
    assert held["prediction"]==predict()
    for k,r in held["rows"].items():
        pred = predict()[k]
        for i,p in enumerate(("native","trial")):
            got = r["result"][p]
            assert got["plan"]["tasks"]==pred["tasks"][i] and got["plan"]["width"]==pred[p]
        print(k,pred["hot"],"  ",end="")
        paired(r)
    for k in ("delivery","repeat"):
        r = load(k)
        for item in ("attention","layer","step","setup","eager"):
            print(k,item,end="")
            paired(r[item])
        for kind,f in r["forks"].items():
            for mode,rows in f.items():
                print(kind,mode,"finish A,B,join",*[median(t) for t in zip(*rows)],
                      "gap",round(median(c-max(a,b) for a,b,c in rows),3))
    for n,r in load("addresses")["samples"].items():
        print(n,"addresses, 28 reads",end="")
        paired(r)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results",type=Path,default=Path(__file__).with_name("results"))
    ap.add_argument("--dram",type=float,default=1.0,help="hypothetical bandwidth multiplier")
    args = ap.parse_args()
    if args.dram<=0:
        ap.error("positive multiplier required")
    run(args.results,args.dram)
