"""Exact small planning problems. Python standard library, no device required."""
from itertools import combinations, product
from math import ceil, inf
from statistics import mean, median


def chain_table(cost, n):
    """Best prefix cost and last cut at each position. Missing arcs are illegal."""
    table = [(0, None)]
    for j in range(1, n+1):
        value, pred = min((table[i][0] + cost.get((i, j), inf), i) for i in range(j))
        table.append((value, pred if value < inf else None))
    return table


def path_to(table, j):
    if table[j][0] == inf:
        return ()
    path = []
    while j is not None:
        path.append(j)
        j = table[j][1]
    return tuple(reversed(path))


def chain(cost, n):
    """Display all optimal prefixes. For the final path alone use path_to(table, n)."""
    table = chain_table(cost, n)
    return [(v, path_to(table, j)) for j, (v, _) in enumerate(table)]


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


def bucket_inputs(samples, capacity, limit):
    samples, capacity = tuple(samples), tuple(capacity)
    if any(r <= 0 or w <= 0 for r, w, _ in samples):
        raise ValueError("positive demand sizes and weights required")
    if any(i >= j for i, j in zip((0,)+capacity, capacity)):
        raise ValueError("capacities must be positive and strictly increasing")
    if limit < 0:
        raise ValueError("negative bucket limit")
    return samples, capacity, min(limit, len(capacity))


def cover(samples, capacity, opening, runtime, limit):
    """Smallest fitting selected bucket. samples are (rows, weight, context)."""
    samples, capacity, limit = bucket_inputs(samples, capacity, limit)
    if not samples:
        return 0, ()
    largest = max(r for r, _, _ in samples)
    edge = {(i,j):opening[j]+sum(w*runtime(x,j) for r,w,x in samples if i<r<=j)
            for i,j in combinations((0,)+capacity, 2)}
    prev, parent = {0: 0}, {}
    best = (inf, 0, 0)
    for k in range(1, limit+1):
        nxt = {}
        for j in capacity:
            value, pred = min(((v+edge[i,j], i) for i,v in prev.items() if i<j),
                              default=(inf, None))
            if value == inf:
                continue
            nxt[j], parent[k,j] = value, pred
            if j >= largest:
                best = min(best, (value, k, j))
        prev = nxt
    value, k, j = best
    path = []
    while k:
        path.append(j)
        j = parent[k,j]
        k -= 1
    return value, tuple(reversed(path))


def enumerate_cover(samples, capacity, opening, runtime, limit):
    samples, capacity, limit = bucket_inputs(samples, capacity, limit)
    def cost(p):
        total = sum(opening[j] for j in p)
        for r,w,x in samples:
            j = next((k for k in p if k>=r),None)
            if j is None:
                return inf
            total += w*runtime(x,j)
        return total
    # Both algorithms break ties by fewer buckets, then smaller cuts from the end.
    choices = (p for k in range(limit+1) for p in combinations(capacity,k))
    return min(((cost(p),p) for p in choices),
               key=lambda z: (z[0], len(z[1]), z[1][::-1]))


def facility(variants, groups, opening, space, budget, cost, feature=0):
    """cost[g,j] already includes every member's weight. inf means illegal."""
    variants, groups = tuple(variants), tuple(groups)
    if not groups:
        return feature, (), ()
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


def savings(sample, method, uses=100, setup_us=5000):
    """One observation is the difference of two batch means (100 calls each)."""
    diff = paired(sample, method)
    threshold = setup_us / uses
    above = [v - threshold for v in diff if v > threshold]
    below = [v - threshold for v in diff if v < threshold]
    return dict(median_us=median(diff), mean_us=mean(diff), above=len(above),
                gain_us=sum(above), loss_us=-sum(below),
                estimated_net_us=uses * mean(diff) - setup_us)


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
            print("  weights",w,"weighted mean regret vs paired medians (us)",round(regret,3))


if __name__=="__main__":
    synthetic()
    print("mean,p99,max",queue({0:20}),queue({99:20}))
