"""Replay a constrained Game of 24. Score partial solutions before grading them."""
import argparse
from functools import lru_cache
import json
from math import exp, log, isfinite
from pathlib import Path
from cards import LIMIT, TARGET, menu, moves, possible, propose, puzzles


class Record:
    def __init__(self,path):
        data = json.loads(path.read_text())
        self.roots = list(map(tuple,data["roots"]))
        assert self.roots==puzzles() and data["limit"]==LIMIT
        self.menus,self.judges = [{tuple(t["state"]):t for t in data[k]}
                                 for k in ("propose","judge")]
        for s,r in self.menus.items():
            assert len(r["logits"])==len(menu(s))
            assert all(map(isfinite,r["logits"]))
        self.margin = {s:t["logits"][0]-t["logits"][1] for s,t in self.judges.items()}
        assert all(map(isfinite,self.margin.values()))

    def children(self,s,k):
        return propose(s,self.menus[s]["logits"],k)

    @lru_cache(None)
    def reachable(self,s,k):
        # Diagnostic only. Even a solvable puzzle can be lost before ranking.
        if len(s)==2:
            return TARGET in moves(s)
        return any(self.reachable(t,k) for t,z in self.children(s,k))


def search(rec,root,k,width,rule):
    # Each retained state has one witness (the most likely proposed path).
    live = {root:(0.,())}
    history = []
    proposals = judges = tokens = 0
    while len(next(iter(live)))>2:
        candidates = {}
        for s,(score,path) in live.items():
            row = rec.menus[s]
            proposals += 1
            tokens += row["length"]
            maximum = max(row["logits"])
            base = maximum+log(sum(exp(z-maximum) for z in row["logits"]))
            for child,z in rec.children(s,k):
                new = score+(z-base)
                if child not in candidates or new>candidates[child][0]:
                    candidates[child] = (new,path+((s,child),))
        def key(t):
            p = candidates[t][0]
            if rule=="proposal":
                return (-p,t)
            return (-rec.margin[t],-p,t)
        if rule=="judge":
            judges += len(candidates)
            tokens += sum(rec.judges[t]["length"] for t in candidates)
        chosen = sorted(candidates,key=key)[:width]
        live = {t:candidates[t] for t in chosen}
        history.append((candidates,chosen))
    # Only now try the last operation on the surviving pairs, without using the LM.
    answers = [path+((s,TARGET),) for s,(score,path) in live.items() if TARGET in moves(s)]
    return history,answers,(proposals,judges,tokens)


def witness(path):
    return " -> ".join(moves(s)[t] for s,t in path)


def show(rec,root,k,width,rule):
    history,answers,cost = search(rec,root,k,width,rule)
    print(root,rule,"top",k,"width",width,"cost",cost)
    for i,(pool,keep) in enumerate(history,1):
        for s,(p,path) in pool.items():
            parent,_ = path[-1]
            print("level",i,"from",parent,moves(parent)[s],"to",s,"path",round(p,4),
                  "margin",rec.margin[s],"possible",possible(s),"reachable",rec.reachable(s,k),
                  "keep" if s in keep else "prune")
    print("solutions",list(map(witness,answers)))
    # Diagnose after the decision. The score table contains the *full* menu,
    # even for a move outside the proposal limit.
    if rule=="judge":
        print("audit: three-card states and all ranks leading to a winning pair")
        for pool,keep in history:
            for s in pool:
                if len(s)!=3:
                    continue
                options = zip(menu(s).values(),rec.menus[s]["logits"],strict=True)
                ranked = sorted(options,key=lambda item:-item[1])
                print(s,"keep" if s in keep else "prune",
                      [(rank,moves(s)[t]) for rank,(t,_) in enumerate(ranked,1)
                       if TARGET in moves(t)])


def summary(rec,k,width,rule):
    successes = []
    available = []
    losses = []
    feasible_after_loss = []
    work = [0,0,0]
    for i,root in enumerate(rec.roots,1):
        history,answers,cost = search(rec,root,k,width,rule)
        work = [x+y for x,y in zip(work,cost,strict=True)]
        if rec.reachable(root,k):
            available.append(i)
        if answers:
            successes.append(i)
        for depth,(pool,keep) in enumerate(history,1):
            if any(rec.reachable(t,k) for t in pool) and not any(rec.reachable(t,k) for t in keep):
                losses.append((i,depth))
                if any(possible(t) for t in keep):
                    feasible_after_loss.append(i)
    assert set(successes).isdisjoint(i for i,d in losses)
    assert len(successes)+len(losses)==len(available)
    print(k,width,rule,"reachable",len(available),"solved",len(successes),"cost",work)
    return successes,losses,feasible_after_loss


def widen_last(rec):
    # Intervene only at the last ranking. Earlier winners remain fixed.
    pools = [search(rec,s,4,1,"judge")[0][-1][0] for s in rec.roots]
    for k in range(1,5):
        total = hit = won = positive = wrong = mentions = missed = 0
        score = 0.
        for pool in pools:
            # Width one: one parent, children in descending proposal order.
            rows = list(pool)[:k]
            total += len(rows)
            best = min(rows,key=lambda s:(-rec.margin[s],-pool[s][0],s))
            score += rec.margin[best]
            # These labels are for diagnosis, not inputs to the sort.
            hit += any(TARGET in moves(s) for s in rows)
            ok = TARGET in moves(best)
            won += ok
            positive += rec.margin[best]>0
            wrong += rec.margin[best]>0 and not ok
            mentions += 24 in best
            missed += 24 in best and not ok
        print("last only",k,"rated",total,"mean margin",round(score/len(pools),5),
              "hit",hit,"won",won,"positive",positive,"false positive",wrong,
              "has 24",mentions,"of which lost",missed)


def report(rec):
    print("roots, menus, judgments",len(rec.roots),len(rec.menus),len(rec.judges))
    for k in range(1,LIMIT+1):
        for width in (1,2,4):
            for rule in ("proposal","judge"):
                wins,lost,feasible = summary(rec,k,width,rule)
                if k==4 and width==1:
                    print("solved",wins,"lost (task,level)",lost)
                    print("still solvable at loss",feasible)
    widen_last(rec)
    for i in (1,18,23,28):
        print("task",i)
        for rule in ("proposal","judge"):
            show(rec,rec.roots[i-1],4,1,rule)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=Path(__file__).resolve().parents[1]/"results/quality/cards.json")
    parser.add_argument("--task",type=int,choices=range(1,33))
    parser.add_argument("--k",type=int,choices=range(1,LIMIT+1),default=4)
    parser.add_argument("--width",type=int,default=1)
    args = parser.parse_args()
    if args.width<1:
        parser.error("width must be positive")
    rec = Record(args.data)
    if args.task:
        for rule in ("proposal","judge"):
            show(rec,rec.roots[args.task-1],args.k,args.width,rule)
    else:
        report(rec)
