"""Enumerate a finite space, then evaluate two search policies on disjoint samples."""
import argparse
import ctypes as ct
from itertools import product
import json
import math
from pathlib import Path
from random import Random
from statistics import median
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter_ns

ROOT = Path(__file__).resolve().parent
# m,k,n,h,trans. The last two graphs do not determine either list of trials.
GRAPHS = {"start": (48,32,64,32,1), "row": (32,96,67,12,0), "column": (64,16,33,128,1)}
ALL = ["".join(p) for p in product("01",repeat=3)]
STRATEGIES = {"fixed": ([c for c in ALL if c[1]=="0"], ["000","100","001"]),
              "varied": (ALL, ["000","011","110"])}
# One pilot block per candidate. All audit and repeat blocks are disjoint.
ROUNDS,REPEATS = 11,7


def checked_inputs(dims):
    m,k,n,h,trans = dims
    r, width = (n,m) if trans else (m,n)
    rng = Random(6700)
    def data(size):
        return [rng.randrange(-3,4) for _ in range(size)]
    x,w,v = data(m*k),data(k*n),data(h*width)
    # Integer oracle. All partial sums are < 2**24 in this suite.
    assert 27*k*width < 2**24
    c = [[sum(x[i*k+t]*w[t*n+j] for t in range(k)) for j in range(n)] for i in range(m)]
    y = [sum((c[t][i] if trans else c[i][t])*v[j*width+t] for t in range(width))
         for i in range(r) for j in range(h)]
    args = [(ct.c_float*len(a))(*a) for a in (x,w,v)]
    return args, y


def build(folder, dims, bits, inputs, expected):
    m,k,n,h,trans = dims
    options = dict(M=m,K=k,N=n,H=h,TRANS=trans,PACK=bits[0],COL=bits[1],FOUR=bits[2])
    library = folder/(bits+".so")
    start = perf_counter_ns()
    subprocess.run(["cc","-std=c11","-O3","-ffp-contract=off","-fPIC","-shared",
                    *(f"-D{key}={value}" for key,value in options.items()),
                    ROOT/"product.c","-o",library],check=True)
    kernel = ct.CDLL(str(library)).apply
    kernel.restype = None
    kernel.argtypes = [ct.POINTER(ct.c_float)]*6
    setup = perf_counter_ns()-start
    y = (ct.c_float*len(expected))(*([math.nan]*len(expected)))
    args = [*inputs,(ct.c_float*(k*n))(),(ct.c_float*(m*n))(),y]
    def call():
        kernel(*args)
    call()
    if list(y)!=expected:
        raise ValueError((bits,"wrong value"))
    return setup, call


def measure(dims):
    inputs, expected = checked_inputs(dims)
    counts = 5
    rng = Random(921)
    order = ALL.copy()
    rng.shuffle(order)
    with TemporaryDirectory() as folder:
        candidates = {c:build(Path(folder),dims,c,inputs,expected) for c in order}
        def block(keys):
            keys = list(keys)
            rng.shuffle(keys)
            sample = {}
            for c in keys:
                call = candidates[c][1]
                start = perf_counter_ns()
                for _ in range(counts):
                    call()
                sample[c]=perf_counter_ns()-start
            return sample
        pilot = block(ALL)
        winners = {k:best(pilot,s) for k,(_,s) in STRATEGIES.items()}
        audit = [block(ALL) for _ in range(ROUNDS)]
        repeat = [block(sorted(set(winners.values()))) for _ in range(REPEATS)]
        return dict(dims=dims,calls=counts,build={c:b for c,(b,_) in candidates.items()},
                    pilot=pilot,audit=audit,repeat=repeat)


def best(times,items):
    return min(items,key=lambda c:(times[c],c))


def check_table(table,keys):
    if set(table)!=set(keys) or any(type(v) is not int or v<=0 for v in table.values()):
        raise ValueError("incomplete candidate set or invalid nanoseconds")


def validate(name, data):
    if tuple(data["dims"])!=GRAPHS[name] or data["calls"]!=5:
        raise ValueError("wrong graph or repeat count")
    pilot, compiled = data["pilot"], data["build"]
    audit, repeat = data["audit"], data["repeat"]
    if len(audit)!=ROUNDS or len(repeat)!=REPEATS:
        raise ValueError("incomplete rounds")
    for table in [pilot,compiled,*audit]:
        check_table(table,ALL)
    choices = {key:best(pilot,s) for key,(_,s) in STRATEGIES.items()}
    for row in repeat:
        check_table(row,choices.values())
    return choices


def analyze(name, data):
    choices = validate(name, data)
    pilot, compiled = data["pilot"], data["build"]
    audit, repeat = data["audit"], data["repeat"]
    t = {c:median(row[c] for row in audit)/5 for c in ALL}
    u = best(t,ALL)
    print(name, "ns/call", " ".join(f"{c}={t[c]:.1f}" for c in ALL))
    out = {}
    for key,(r,s) in STRATEGIES.items():
        assert set(s)<=set(r)<=set(ALL) and len(set(s))==3
        a,b,q = best(t,r),best(t,s),choices[key]
        # Use integer block times until presentation.
        loss = [median(row[z] for row in audit)-median(row[y] for row in audit)
                for y,z in [(u,a),(a,b),(b,q)]]
        assert min(loss)>=0
        bld = sum(compiled[c]+pilot[c] for c in s)
        per = median(row[q] for row in repeat)/5
        out[key]=(bld,per)
        print(" ",key,"U R S q",u,a,b,q,"loss",*(f"{v/5:.1f}" for v in loss),
              "setup_ns",bld,"repeat_ns",per)
        elapsed, ready = 0, []
        for c in s:
            elapsed += compiled[c]+pilot[c]
            if elapsed > 150_000_000:
                break
            ready.append(c)
        print("    prefix by 150 ms", ready, "pick", best(pilot,ready) if ready else "none")
    a,b = choices.values()
    print("  repeat fixed-varied ns",*((r[a]-r[b])/5 for r in repeat))
    return out


def report(db):
    if set(db)!=set(GRAPHS):
        raise ValueError("wrong study suite")
    estim = {g:analyze(g,db[g]) for g in GRAPHS}
    # Two deployments with the same set of artifacts but different call frequencies.
    for mix in [(8,8),(4000,80),(80,4000)]:
        for key in STRATEGIES:
            total = sum(estim[g][key][0]+count*estim[g][key][1]
                        for g,count in zip(("row","column"),mix))
            print(mix,key,"modeled_ms",round(total/1e6,3))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    opts = cli.add_mutually_exclusive_group()
    opts.add_argument("--measure",type=Path,help="fresh JSON file, needs a C compiler")
    opts.add_argument("--read",type=Path,default=ROOT/"results/study.json")
    args = cli.parse_args()
    if args.measure:
        db = {g:measure(d) for g,d in GRAPHS.items()}
        with args.measure.open("x") as f:
            json.dump(db,f,indent=2)
            f.write("\n")
    else:
        db = json.loads(args.read.read_text())
    report(db)
