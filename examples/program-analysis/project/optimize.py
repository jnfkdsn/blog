"""Plan, verify the rewritten SSA, then lower checked addresses to guard + place."""
from copy import deepcopy
from dataclasses import dataclass
from source import CASES, compile_input, summary, fingerprint, substitute, verify, dump
from ranges import ranges, extract, hull


@dataclass(frozen=True)
class Impact:
    returns: bool
    hit: object  # index i that can be overwritten during iteration i, or None


def impact(site,contract,j):
    if j>=contract.length:
        return Impact(False,None)
    # idx begins at physical cell 1.
    i = contract.start+j-1
    lo,hi = site.index
    return Impact(True,i if lo<=i<=hi else None)


@dataclass(frozen=True)
class Decision:
    reuse: bool
    after: object
    omit: frozenset


def decide(site,effect):
    omit = set()
    if 0<=site.index[0] and site.index[1]<3:
        omit.update([site.first,site.second])
    reuse, after = False,None
    if effect.returns:
        after = site.previous
        if effect.hit is None:
            reuse = True
        else:
            # Narrow the written value *at a collision*, before merging.
            a,b = site.bias
            after = hull(after,(effect.hit+a,effect.hit+b))
        if 0<=after[0] and after[1]<3:
            omit.add(site.table)
    # A failing call is kept. Make no claims about the following data load.
    return Decision(reuse,after,frozenset(omit))


def lower(bodies,omit=frozenset()):
    """A checked addr expands into two operations. Omit only certified guards."""
    irs = deepcopy(bodies)
    for fn,body in irs.items():
        for block,code in body.graph.items():
            result = []
            for row in code:
                if row[0]!="addr":
                    result.append(row)
                    continue
                _,name,view,index = row
                if fn!="scan" or name not in omit:
                    result.append(("check",view,index))
                result.append(("place",name,view,index))
            body.graph[block] = result
    return irs


def rewrite(fs,m,site,decision):
    # Always start from the checked, unoptimized snapshot of this revision.
    changed = deepcopy(m)
    body = changed["scan"]
    if decision.reuse:
        substitute(body,{site.again:site.row})
        del body.types[site.again]
        if site.second in decision.omit:
            del body.types[site.second]
        for code in body.graph.values():
            code[:] = [r for r in code if not (
                (r[0]=="load" and r[1]==site.again) or
                (r[0]=="addr" and r[1]==site.second and site.second in decision.omit))]
    verify(fs["scan"],body)
    return lower(changed,decision.omit)


@dataclass
class Result:
    ranges: object
    site: object
    impact: Impact
    plan: Decision
    code: dict
    redone: tuple


class Builder:
    """Incremental analysis on a fixed caller. Cache keys are the analysis dependencies."""
    def __init__(self):
        self.scalar = {}
        self.effects = {}
        self.alias = {}
        self.plans = {}

    def build(self,fs,m,contract):
        redone = []

        def get(cache,key,tag,make):
            if key not in cache:
                cache[key] = make()
                redone.append(tag)
            return cache[key]

        key = (fingerprint(m["scan"]),contract.max_count,contract.max_bias)
        info = get(self.scalar,key,"ranges",
                   lambda:ranges(m["scan"],contract.max_count,contract.max_bias))
        site = extract(m["scan"],info)
        j = get(self.effects,fingerprint(m["put"]),"summary",lambda:summary(fs,m))
        e = get(self.alias,(site.index,contract.start,contract.length,j),"alias",
                lambda:impact(site,contract,j))
        plan = get(self.plans,(site,e),"decision",lambda:decide(site,e))
        code = rewrite(fs,m,site,plan)
        return Result(info,site,e,plan,code,tuple(redone))


def report():
    for tag,contract in CASES.items():
        builder = Builder()
        for j in (0,2):
            fs,m = compile_input(j)
            r = builder.build(fs,m,contract)
            if (tag,j)==("overlap",0):
                print("heads",r.ranges.heads,"transfers",r.ranges.transfers)
                print(r.site)
                print("original scan")
                dump(m["scan"])
            print(tag,j,"returns",r.impact.returns,"hit",r.impact.hit,
                  "reuse",r.plan.reuse,"after",r.plan.after,
                  "omit",sorted(r.plan.omit),"redo",*r.redone)
            if tag=="overlap":
                for name in ("put","scan"):
                    print("lowered",name)
                    dump(r.code[name])


if __name__=="__main__":
    report()
