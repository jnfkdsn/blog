"""Post-hoc perturbations of published candidates, NOT independent new trials."""
from collections import Counter
from random import Random

from allocation import COST, SIZE, evaluate, fit, groups, offline, total
from tasks import grade, pick, records


def change(rows, mode, rng):
    def permute(xs):
        return rng.sample(xs,len(xs))
    if mode=="within":
        return [x for block in groups(rows) for x in permute(block)]
    if mode=="regroup":
        blocks = groups(permute(list(range(len(rows)))))
        return [rows[i] for indices in blocks for i in sorted(indices)]
    if mode=="draws":
        return [dict(x,paths=permute(x["paths"])) for x in rows]
    raise ValueError(mode)


def replay(rows, table):
    rotate = evaluate(rows,table,"threshold",-2.,2)
    gain = evaluate(rows,table,"gain",.03,2)
    assert [x["cost"] for x in rotate]==[x["cost"] for x in gain]
    diffs = [x["correct"]-y["correct"] for x,y in zip(gain,rotate,strict=True)]
    return sum(diffs),total(gain,"cost")//COST,total(rotate,"correct"),total(gain,"correct"),diffs


def ceiling(rows):
    # Full hindsight at allocation time. Vary only the answer selector.
    errors = []
    upper = [0,0]
    seen = 0
    for block in groups(rows):
        hit,win = [],[]
        for x in block:
            seen += 1
            hit.append([0])
            win.append([0])
            for n in range(1,len(x["paths"])+1):
                pool = x["paths"][:n]
                hit[-1].append(int(any(grade(x,y) for y in pool)))
                win[-1].append(int(grade(x,pick(x,pool))))
                if hit[-1][-1]!=win[-1][-1]:
                    errors.append((seen,n))
        for i,curves in enumerate((hit,win)):
            upper[i] += offline(curves,2*SIZE)[0]
    print("hindsight, perfect vs current",upper,"task and prefix length with misranking",errors)


def main():
    table = fit(records("fit"))
    original = records("test")
    for name,data in (("test",original),("dev",records("dev"))):
        print(name,end=" ")
        ceiling(data)
    print("original: difference, attempts, rotate, gain, by group",replay(original,table))
    index = {tuple(x["factors"]):i for i,x in enumerate(original,1)}
    for mode in ("within","regroup","draws"):
        delta,spent = [],[]
        for trial in range(160):
            seed = f"48-{mode}-{trial}"
            rows = change(original,mode,Random(seed))
            d,n,r,g,changes = replay(rows,table)
            delta.append(d)
            spent.append(n)
            if d<0 and min(delta[:-1],default=0)>=0:
                i = changes.index(min(changes))
                print("first loss",seed,n,r,g,changes)
                group = groups(rows)[i]
                print("group",i+1,"original task IDs",[index[tuple(x["factors"])] for x in group])
                counts = []
                for method,p in (("threshold",-2.),("gain",.03)):
                    v, = evaluate(group,table,method,p,2)
                    print(method,"attempts", v["counts"],"chosen",v["answers"])
                    counts.append(v["counts"])
                for x,a,b in zip(group,*counts,strict=True):
                    if a!=b:
                        print(x["factors"],[p["answer"] for p in x["paths"][:max(a,b)]])
        print(mode,"attempts",min(spent),max(spent),"delta",min(delta),sum(delta)/len(delta),
              max(delta),"negative",sum(d<0 for d in delta),"ties",delta.count(0))
        print("histogram",sorted(Counter(delta).items()))


if __name__=="__main__":
    main()
