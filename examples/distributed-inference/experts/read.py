"""Replay the logical packets, both permutations and declared byte counts. No torch."""
import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent / "results"


def load(name):
    return json.loads(name.read_text())


def counts(picks, origins, owner, size):
    work = [[0]*size for _ in range(size)]
    rows = [[0]*size for _ in range(size)]
    for a, ids in zip(origins, picks, strict=True):
        ranks = [owner(e) for e in ids]
        for b in ranks:
            work[a][b] += 1
        for b in set(ranks):
            rows[a][b] += 1
    return work, rows


def remote(m):
    return sum(n for i, row in enumerate(m) for j, n in enumerate(row) if i != j)


def check(record, real):
    keys, src = record["keys"], record["origin"]
    assert keys == ([[0,1,7], [1,1,7]] if real else [[0,1,32],[1,2,7],[2,1,0],[3,1,7]])
    assert src == ([0,1] if real else [0,0,1,1])
    assert record["transfer"] == ([0]*3 if real else [0,68,68])
    k, width = (8,2048) if real else (2,8)
    assert record["hidden"] == width
    runs = record["runs"]
    order = ["base","padded"] if real else ["base","padded","flip","next_out","next_wrong","late","new"]
    assert set(runs) == set(order)
    for step, name in enumerate(order):
        m = runs[name]
        ver = int(name == "new")
        assert (m["version"], m["step"]) == (ver, step), "version"
        slots = [[96,171,198],[226,247],[11,80,128]] if real else (
            [[0,1],[4,3],[2,5]] if ver else [[0,1],[2,3],[4,5]])
        owner = {e: r for r, group in enumerate(slots) for e in group}
        ids = m["ids"]
        assert len(ids) == len(keys) and all(len(x) == len(set(x)) == k for x in ids)
        assert len(m["alpha"]) == len(keys)
        for a in m["alpha"]:
            assert len(a) == k and min(a) >= 0 and abs(sum(a)-1) < 1.e-6
        work, rows = counts(ids, src, owner.__getitem__, 3)
        assert rows == m["sent"], "dedup"
        cap = m["splits"]
        padded = name == "padded"
        assert cap == ([[2]*3]*3 if padded else rows), "splits"
        arrivals, jobs, tickets = [[] for _ in range(3)], [[] for _ in range(3)], [[] for _ in range(3)]
        for a in range(3):
            for b in range(3):
                segment = []
                for i, t in enumerate(n for n,r in enumerate(src) if r==a):
                    picks = [j for j,e in enumerate(ids[t]) if owner[e]==b]
                    if not picks:
                        continue
                    tag = [ver,step,*keys[t],i] + [-1]*(2*k)
                    for j in picks:
                        e = ids[t][j]
                        slot = slots[b].index(e)
                        tag[6+2*j:8+2*j] = [e,slot]
                        jobs[b].append([slot,len(arrivals[b]),j])
                    arrivals[b].append(tag)
                    segment.append(tag[:6])
                for _ in range(cap[a][b]-len(segment)):
                    arrivals[b].append([-1]*(6+2*k))
                    segment.append([-1]*6)
                tickets[a].extend(reversed(segment))
        assert arrivals == m["received"], "wire header"
        assert list(map(sorted,jobs)) == m["work"], "expanded"
        assert tickets == m["back"], "return order"
        for field in ("relative","after_side","wrong","first"):
            assert len(m[field]) == len(src) and all(math.isfinite(v) for v in m[field])
        assert all(0 <= v < 2.e-6 for v in m["relative"]+m["after_side"]), "output"
        if name in ("new","late","padded"):
            assert ids == runs["base"]["ids"] and m["first"] == runs["base"]["first"]
        payload = remote(cap) * (8*(6+2*k)+4*k+width*4+6*8+width*4)
        ctrl = 0 if padded else 6*8
        print(name, "tasks", list(map(len,jobs)), "remote", remote(work), "rows", remote(rows),
              "sent slots", remote(cap), "bytes", payload+ctrl, "max error", max(m["relative"]))
    base = runs["base"]
    for run in runs.values():
        assert run["alpha"] == base["alpha"], "coeff"
    if real:
        assert all(0.0008 < v < 0.0011 for v in base["crossed"]) and len(base["crossed"])==2
    else:
        assert base["ids"] == [[0,4],[4,5],[1,4],[2,5]]
        assert base["alpha"] == [[.25,.75],[.25,.75],[.5,.5],[.75,.25]]
        assert runs["flip"]["ids"] == [[0,4],[5,4],[1,4],[2,5]]
        assert min(base["wrong"])>.6 and runs["flip"]["first"][1]!=base["first"][1]
        assert runs["next_out"]["ids"] != runs["next_wrong"]["ids"]
        for nm, key in [("new","scale_error"),("late","slot_error")]:
            a,b,c = runs[nm][key]
            assert a==0 and min(b,c)>0, key


def route_counts(r):
    assert r["experts"]==256 and r["hidden"]==2048
    picks = sum(r["picks"], [])
    assert len(picks)==16 and all(len(set(p)) == len(p)==8 and min(p)>=0 and max(p)<256 for p in picks)
    src = [0]*8+[1]*8
    for name, model in [("block", lambda e:e//64), ("stripe",lambda e:e%4)]:
        R,D = counts(picks,src,model,4)
        hosts = [int(any(model(e)>=2 for e in row)) for row in picks]
        print(name, "tasks", R[:2], "rows",D[:2], "remote", remote(R),remote(D),
              "other node by rank",sum(sum(x[2:]) for x in D), "unique",sum(hosts))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, help="directory written by exchange.py")
    args = p.parse_args()
    for name in (["small","qwen"] if not args.run else ["exchange"]):
        root = args.run or HERE
        data = load(root / (name+".json"))
        real = data["hidden"] == 2048
        check(data, real)
        if real:
            r = load(root / "routes.json")
            assert [a[-1] for a in r["picks"]] == data["runs"]["base"]["ids"]
            route_counts(r)
