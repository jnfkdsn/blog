"""Two requests, one bidirectional copy engine and one compute engine."""
from itertools import permutations


def schedule(copy,compute,widths=(4,5,3),single=False):
    copy,compute = tuple(copy),tuple(compute)
    if sorted(copy)!=["D0","D1","U0","U1"] or sorted(compute)!=["K0","K1"]:
        raise ValueError("expected both complete engine orders")
    duration = dict(zip("UKD",widths))
    pred = {name:set() for name in (*copy,*compute)}
    for sequence in [copy,compute,("U0","K0","D0"),("U1","K1","D1")]:
        for a,b in zip(sequence,sequence[1:]):
            pred[b].add(a)
    if single:
        first,second = [v[1] for v in copy if v.startswith("U")]
        pred["U"+second].add("D"+first)
    end = {}
    while pred:
        v = next((v for v,parents in pred.items() if parents<=end.keys()),None)
        if v is None:
            return None   # waiting cycle
        end[v] = max((end[u] for u in pred.pop(v)),default=0)+duration[v[0]]
    return max(end.values()),{v:(t-duration[v[0]],t) for v,t in end.items()}


def optimum(widths=(4,5,3),single=False):
    feasible = []
    for copy in permutations(["U0","D0","U1","D1"]):
        for compute in permutations(["K0","K1"]):
            out = schedule(copy,compute,widths,single)
            if out is not None:
                feasible.append((out[0],copy,compute,out[1]))
    return min(feasible)


def reachable(edges, start, end):
    seen = {start}
    while True:
        more = {v for u,v in edges if u in seen}-seen
        if not more:
            return end in seen
        seen.update(more)


def overwrite(mapped, after):
    # Q finishes reading before it writes. P uses either a snapshot or mapped H.
    order = [("Q.read","Q.write"), ("U","K"), ("K","D"), (after,"Q.write")]
    return reachable(order,"K" if mapped else "U","Q.write")


if __name__=="__main__":
    for waits in ("submit","U","K"):
        print("write after",waits,"copy safe",overwrite(False,waits),
              "mapped safe",overwrite(True,waits))
    for duration in [(4,5,3),(8,2,5)]:
        for single in (False,True):
            print(duration,"single slot",single,optimum(duration,single))
    assert schedule(("D0","U0","U1","D1"),("K0","K1")) is None
    assert optimum()[0]==17 and optimum(single=True)[0]==24
    assert schedule(("U1","D1","U0","D0"),("K1","K0"),single=True)[0]==24
    assert schedule(("U1","U0","D1","D0"),("K1","K0"),single=True) is None
