"""A differential check on the exact scan language, including external events."""
from collections import Counter
from itertools import product
from source import CASES, compile_input
from optimize import Builder, lower, rewrite
from machine import execute, original, model, dispatch


def sweep():
    for label,contract in CASES.items():
        builder = Builder()
        for j in (0,2):
            fs,module = compile_input(j)
            version = builder.build(fs,module,contract)
            fresh = Builder().build(fs,module,contract)
            assert (version.ranges,version.site,version.impact,version.plan,version.code)==(
                fresh.ranges,fresh.site,fresh.impact,fresh.plan,fresh.code)
            before = lower(module)
            n, base, after, outcomes = 0,Counter(),Counter(),Counter()
            for indices,count,bias in product(product(range(-1,4),repeat=3),
                                              range(contract.max_count+1),range(contract.max_bias+1)):
                args = (contract,indices,count,bias)
                expected = model(j,*args)
                unoptimized,w1 = execute(before,*args)
                hit,(optimized,w2) = dispatch(contract,version.code,before,*args)
                assert hit and expected==original(module,*args)==unoptimized==optimized, (j,args)
                base.update(w1)
                after.update(w2)
                n += 1
                outcomes[expected.result] += 1
            print(label,j,n,"fail",outcomes["bounds"],"checks",base["check"],after["check"],
                  "loads",base["load"],after["load"])


def stale():
    layout = CASES["overlap"]
    fs0,m0 = compile_input(0)
    fs2,m2 = compile_input(2)
    b = Builder()
    old = b.build(fs0,m0,layout)
    new = b.build(fs2,m2,layout)
    # Negative control. Keep the new put but force the old reuse decision.
    # Restore *every* check, to isolate the effect of the missing load.
    from dataclasses import replace
    bad = rewrite(fs2,m2,new.site,replace(old.plan,omit=frozenset()))
    diff = Counter()
    for indices,count,bias in product(product(range(-1,4),repeat=3),range(4),range(3)):
        args = (layout,indices,count,bias)
        correct, _ = execute(new.code,*args)
        wrong, _ = execute(bad,*args)
        if correct!=wrong:
            if correct.result=="bounds":
                assert wrong.result!="bounds"
                diff["failure"] += 1
            else:
                assert correct.events!=wrong.events and correct.result==wrong.result
                assert correct.cells==wrong.cells
                diff["event"] += 1
    print("old reuse with all checks",dict(diff))
    for bias in (1,2):
        args = (layout,(0,0,2),2,bias)
        for label,body in (("source",lower(m2)),("updated",new.code),("stale",bad)):
            event,work = execute(body,*args)
            print("bias",bias,label,event,"checks",work["check"],"loads",work["load"])
    chosen,obs = dispatch(CASES["small bias"],b.build(fs2,m2,CASES["small bias"]).code,
                          lower(m2),*args)
    print("small bias version eligible",chosen,"fallback",obs[0])


if __name__=="__main__":
    sweep()
    stale()
    cfg = CASES["same start"]
    version = Builder().build(*compile_input(2),cfg)
    print("same start j=2 inferred",version.plan.after)
    for b in (1,2):
        obs,_ = execute(version.code,cfg,(0,0,0),3,b)
        print("  bias",b,obs)
