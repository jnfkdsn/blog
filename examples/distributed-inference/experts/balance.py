"""Discrete placement, replica feasibility and delayed switching. Standard library."""
import argparse
import json
from collections import deque
from itertools import combinations
from pathlib import Path

TASKS = (9,8,7,6,5,1)
PAIRS = [[(0,3)]*5+[(0,4)]*4+[(3,4)], [(1,2)]*7+[(1,5)]]


def greedy(loads):
    groups = [[], []]
    for e in sorted(range(6), key=lambda e: -loads[e]):
        r = min((r for r in (0,1) if len(groups[r])<3),
                key=lambda r: sum(loads[i] for i in groups[r]))
        groups[r].append(e)
    return groups


def metric(loads, left):
    n = sum(loads[i] for i in left)
    return max(n, sum(loads)-n)


def all_left():
    return combinations(range(6),3)


def traffic(left):
    # Source and destination coincide for a local pair. Count one remote row if either pick is off-rank.
    return [sum(any(int(e not in left)!=r for e in row) for row in pairs) for r,pairs in enumerate(PAIRS)]


def scan(upstream=None):
    scores = []
    for cs in combinations(range(1,11),6):
        loads = cs[::-1]
        groups = greedy(loads)
        if upstream:
            import torch
            physical, inverse, replicas = upstream(torch.tensor([loads]),6,1,1,2)
            assert physical[0].tolist() == sum(groups,[]) and replicas[0].tolist() == [1]*6
            assert all(int(inverse[0,int(e),0])==i for i,e in enumerate(physical[0]))
        scores.append(metric(loads,groups[0])-min(metric(loads,q) for q in all_left()))
    assert [sum(e in p for g in PAIRS for p in g) for e in range(6)] == list(TASKS)
    print("cases, suboptimal, gap",len(scores),sum(x>0 for x in scores),max(scores))
    for c in (18,19,20):
        options = [(max(traffic(l)),sum(traffic(l)),l) for l in all_left() if metric(TASKS,l)<=c]
        _,_,l = min(options)
        print("max <=",c,"left",l,"traffic",traffic(l),"choices",len(options))


def feasible(loads, where, p, limit):
    # Integer augmenting paths. Rows are experts, columns are ranks.
    n = len(loads)
    s, t = n+p, n+p+1
    cap = [[0]*(t+1) for _ in range(t+1)]
    for e, count in enumerate(loads):
        cap[s][e] = count
        for r in where[e]:
            cap[e][n+r] = count
    for r in range(p):
        cap[n+r][t] = limit
    while True:
        previous = {s:s}
        q = deque([s])
        while q and t not in previous:
            u = q.popleft()
            for v, c in enumerate(cap[u]):
                if c and v not in previous:
                    previous[v] = u
                    q.append(v)
        if t not in previous:
            break
        v = t
        delta = sum(loads)
        while v != s:
            u = previous[v]
            delta = min(delta,cap[u][v])
            v = u
        v = t
        while v != s:
            u = previous[v]
            cap[u][v] -= delta
            cap[v][u] += delta
            v = u
    return not any(cap[s]), [row[:n] for row in cap[n:n+p]]


def switch(delay, charge):
    # The placement decision uses only the previous two complete windows.
    windows = [0,0,1,1,1,0,0,0]
    cost = [[5,3],[3,5]]
    active, commit = 0, None
    use, total = [], 0
    for i, kind in enumerate(windows):
        if commit and i == commit[0]:
            active = commit[1]
            commit = None
        if not commit and i>=2 and windows[i-1] == windows[i-2]:
            target = 1-windows[i-1]
            if target != active:
                total += charge
                if delay:
                    commit = (i+delay,target)
                else:
                    active = target
        total += cost[kind][active]
        use.append(active)
    print("delay", delay, "charge",charge, "used",use,"time",total,"pending",commit)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--eplb",type=Path, help="trusted checkout containing the pinned eplb.py")
    args = p.parse_args()
    fn = None
    if args.eplb:
        import sys, hashlib
        raw = (args.eplb/"eplb.py").read_bytes()
        assert hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()=="26c3987ff019db83a46fd65d186c7ebc4e82913d"
        sys.path.insert(0,str(args.eplb.resolve()))
        from eplb import rebalance_experts as fn
    scan(fn)
    if fn:
        import torch
        layer = torch.tensor([[14,5,11,3,4,2,7,1]])
        physical, inverse, replicas = fn(layer,12,4,2,4)
        print("four groups",physical.tolist(),inverse.tolist(),replicas.tolist())
        for slot, e in enumerate(physical[0]):
            assert slot in inverse[0,e].tolist()
        assert replicas.tolist()==[[3,1,2,1,1,1,2,1]]
    for groups in ([[0,1],[0,1],[2],[2]], [[0,1],[0,2],[1],[2]]):
        for limit in [6,7]:
            print(groups,limit,feasible([7,7,2,2],groups,3,limit))
    for d in (0,1,2):
        switch(d,1)
