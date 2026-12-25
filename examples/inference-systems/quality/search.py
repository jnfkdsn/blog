"""Replay beam expansion against all 1,111 saved four-digit prefix distributions."""
from tasks import RESULTS, TEMP, TREE, CONTROL, digits, records
import math
import json


def expand(rows, active, temp):
    return {s+str(i): p*q for s,p in active.items()
            for i,q in enumerate(digits(rows[s], temp))}


def beam(rows, factors, temp, width, trace=False, prefer_small=True):
    answer = str(math.prod(factors))
    residue = ((factors[0] % 9) * (factors[1] % 9)) % 9
    active = {"":1.}
    calls, failed = 0, None
    for d in range(1, 5):
        calls += len(active)
        scores = expand(rows, active, temp)
        rank = sorted(scores, key=lambda s:(-scores[s], int(s) if prefer_small else -int(s)))
        if factors == CONTROL and d == 2:
            assert scores["31"]==scores["32"]
            print("equal at 31,32", scores["31"], "small first", prefer_small, "kept", rank[:width])
        # Hold all final candidates. Apply both terminal rules to the same set.
        keep = rank if d==4 else rank[:width]
        active = {s:scores[s] for s in keep}
        if trace:
            print(d, [(s,round(scores[s],6)) for s in rank[:5]])
        if failed is None and answer[:d] not in active:
            failed = answer[:d]
    # All four-digit strings are legal, including 0000.
    checked = next((s for s in keep if int(s)%9 == residue), keep[0])
    print("width", width, "expanded", calls, "leaves", len(keep),
          "pruned", failed, "score", keep[0], "check", checked)
    return active, keep[0], checked


def compare_execution(rows, temp):
    x = next(t for t in records("fit",temp) if t["factors"]==list(TREE))
    saved = x["paths"][3]
    assert saved["answer"]=="2596"
    for label,z in (("incremental",saved["scores"]),("full",[rows["2596"[:i]] for i in range(4)])):
        probs = [digits(v,temp)[int(d)] for v,d in zip(z,"2596",strict=True)]
        print(label, [round(p,6) for p in probs], round(math.prod(probs),8))


def solutions():
    for row in json.loads((RESULTS/"interventions.json").read_text())["steps"]:
        assert row["paths"][0] == "2596"
        assert row["paths"][1] == "".join(str(z.index(max(z))) for z in row["scores"][1])
        for t in (1.15, TEMP):
            probs = [digits(z,t)[int(a)] for z,a in zip(row["scores"][0], "2596", strict=True)]
            print(row["text"].splitlines()[-1], "greedy", row["paths"][1], "T", t,
                  [round(p,6) for p in probs], round(math.prod(probs),8))


def selection_curve(leaves, answer):
    # Sample i.i.d. from the saved tree, with a fixed ranking for final selection.
    order = sorted(leaves,key=lambda s:(-leaves[s],s))
    assert order[:2]==["2616",answer] and leaves[order[0]]>leaves[order[1]]>leaves[order[2]]
    assert next(s for s in order if int(s)%9==int(answer)%9)==answer
    a,p = (leaves[s] for s in order[:2])
    print("top error, correct",a,p)
    # Independently evolve three events: saw top error, winning, neither.
    lost,won,empty = 0.,0.,1.
    for n in range(1,65):
        lost,won,empty = lost+(1-lost)*a, won*(1-a)+empty*p, empty*(1-a-p)
        hit = 1-(1-p)**n
        assert abs(won-((1-a)**n-(1-a-p)**n))<1e-14
        assert abs(1-lost-won-empty)<1e-14
        if n in (1,2,3,4,8,16,32,64):
            print("draws",n,"hit",round(hit,8),"winner",format(won,".9g"),
                  "change next",format(empty*p-won*a,".9g"))


def complete(path, factors, temp):
    data = json.loads(path.read_text())
    assert data["factors"] == list(factors) and len(data["scores"]) == 1111
    scores = data["scores"]
    assert all(len(v)==10 and all(map(math.isfinite,v)) for v in scores.values())
    answer = str(math.prod(factors))
    p = {"":1.}
    for d in range(1,5):
        p = expand(scores, p, temp)
        assert len(p)==10**d and abs(sum(p.values())-1)<1e-11
        a = answer[:d]
        rank = sorted(p, key=lambda s: (-p[s],s))
        print(factors, d, a, "rank", rank.index(a)+1, "mass", round(p[a],8))
    if factors == TREE:
        for w in (1,2,3,4,10,1000):
            candidates, _, _ = beam(scores, factors, temp, w, trace=w==4)
            assert all(p[s]==v for s,v in candidates.items())
        selection_curve(p,answer)
        compare_execution(scores,temp)
        print("probability at least one in 8",round(1-(1-p[answer])**8,8))
    else:
        for width in (1,2):
            for small in (True,False):
                _, winner, checked = beam(scores, factors, temp, width, prefer_small=small)
                assert winner == ("3196" if small or width==2 else "3236")
                assert checked == ("3196" if small or width==2 else "3232")


if __name__ == "__main__":
    complete(RESULTS/"tree.json", TREE, TEMP)
    complete(RESULTS/"cool/tree.json", CONTROL, 1.15)
    solutions()
