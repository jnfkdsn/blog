"""Exact small planning problems. Python standard library, no device required."""
from itertools import combinations, product
from math import ceil, inf
from statistics import mean, median


def chain(cost, n):
    # Positions 0..n. Arc (i,j) executes operations i+1 through j.
    table = [(0,(0,))]
    for j in range(1,n+1):
        table.append(min((v + cost.get((i,j),inf), path+(j,))
                         for i,(v,path) in enumerate(table)))
    return table


def chain_check(times):
    t = {key:median(v) for key,v in times.items()}
    c = {tuple(map(int,key)):v for key,v in t.items() if len(key)==2}
    table = chain(c,4)
    rows = {}
    for n in range(4):
        for cuts in combinations(range(1,4),n):
            path = (0,*cuts,4)
            key = "".join(map(str,path))
            rows[key] = sum(c[i,j] for i,j in zip(path,path[1:])),t[key]
    assert table[-1][0] == min(v[0] for v in rows.values())
    return table,rows


def cover(samples, capacity, opening, runtime, limit):
    """Smallest fitting selected bucket. samples are (rows, weight, context)."""
    assert list(capacity)==sorted(set(capacity)) and min(capacity)>0
    assert all(r>0 and w>0 for r,w,_ in samples)
    b = [0]+list(capacity)
    edge = {(i,j):opening[j]+sum(w*runtime(x,j) for r,w,x in samples if i<r<=j)
            for i,j in combinations(b,2)}
    prev, best = {0:(0,())}, (inf,()) if samples else (0,())
    for _ in range(limit):
        nxt = {}
        for j in b[1:]:
            nxt[j] = min(((v+edge[i,j],p+(j,)) for i,(v,p) in prev.items() if i<j),
                         default=(inf,()))
            if all(r<=j for r,_,_ in samples):
                best = min(best,nxt[j])
        prev = nxt
    return best


def enumerate_cover(samples, capacity, opening, runtime, limit):
    def cost(p):
        total = sum(opening[j] for j in p)
        for r,w,x in samples:
            j = next((k for k in p if k>=r),None)
            if j is None:
                return inf
            total += w*runtime(x,j)
        return total
    return min((cost(p),p) for k in range(limit+1) for p in combinations(capacity,k))


def facility(variants, groups, opening, space, budget, cost, feature=0):
    """cost[g,j] already includes every member's weight. inf means illegal."""
    best = (inf,(),())
    for k in range(1,len(variants)+1):
        for p in combinations(variants,k):
            if sum(space[j] for j in p)>budget:
                continue
            c = [min((cost[g,j],j) for j in p) for g in groups]
            best = min(best,(feature+sum(opening[j] for j in p)+sum(v for v,j in c),
                             p,tuple(j for v,j in c)))
    return best


def synthetic():
    items = [(2,3,2),(5,1,5)]
    fee = {2:7,5:7,8:7}
    t = {2:3,5:7,8:4}
    for costs in product((1,3,4,7),repeat=3):
        for k in range(4):
            lookup = dict(zip(fee,costs))
            args = items, list(fee), fee, lambda x,j:lookup[j], k
            assert cover(*args)[0]==enumerate_cover(*args)[0]
    for cap in [[2,5],[2,5,8]]:
        print("cover",cap,cover(items,cap,fee,lambda x,j:t[j],1))
    a,m = {4:2,8:4},{4:1,8:2}
    c = {("X",4):12,("X",8):4,("Y",4):3,("Y",8):7}
    for budget in [1,2,3]:
        print("resident",budget,facility([4,8],"XY",a,m,budget,c))
    assert facility([4,8],"XY",a,m,3,c,feature=2)[0]==15


def splits(b,h,sms=24):
    """Only the specific 15:5, d=64, one-query Flash path in chapter 10."""
    blocks, width, jobs = ceil(h/256), 2*sms, b*5
    if jobs>=.8*width:
        return 1,{}
    scores = {}
    for s in range(1,min(128,width,blocks)+1):
        if s==1 or ceil(blocks/s)!=ceil(blocks/(s-1)):
            waves = jobs*s/width
            scores[s] = waves/ceil(waves)
    return min(s for s,v in scores.items() if v>=.85*max(scores.values())),scores


def queue(extra):
    # FCFS, 100 arrivals two ms apart, service time 1 ms plus a possible pause.
    end, response = 0,[]
    for i in range(100):
        end = max(end,i*2) + 1 + extra.get(i,0)
        response.append(end-i*2)
    return mean(response), sorted(response)[98], max(response)


def paired(sample,method):
    return [b-a for a,b in sample["timings_us"][method]]


def fit(d):
    # Fit on the first process's four designated lengths only.
    values = {x["length"]:median(paired(x,"replay")) for x in d["samples"] if x["length"] in d["train"]}
    m, y = mean(values),mean(values.values())
    slope = sum((h-m)*(v-y) for h,v in values.items()) / sum((h-m)**2 for h in values)
    return {"rows":lambda h:y,"length":lambda h:y+(h-m)*slope}


def evaluate(models, d):
    true = {x["length"]:median(paired(x,"replay")) for x in d["samples"] if x["length"] in d["test"]}
    for name,predict in models.items():
        print(name, "test", [(h,round(predict(h),3),round(v,3)) for h,v in true.items()],
              "MAE", round(mean(abs(predict(h)-v) for h,v in true.items()),3))
        for w in [(1,1,1,1),(7,1,1,1),(1,1,2,6)]:
            # Synthetic horizon: one fixed length per cohort, one optional extra
            # resident variant per cohort, 50 us per call in amortized cost.
            regret = sum(n*abs(true[h]-50) for n,h in zip(w,d["test"])
                         if (predict(h)>50)!=(true[h]>50))/sum(w)
            print("  weights",w,"mean regret (us)",round(regret,3))


if __name__=="__main__":
    synthetic()
    print("mean,p99,max",queue({0:20}),queue({99:20}))
