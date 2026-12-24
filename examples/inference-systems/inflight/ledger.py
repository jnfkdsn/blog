"""Independent replay of a single exclusive frame with known event order.
An observed grant is a promise that the new owner may use it immediately.
A release barrier, if used, must already have fired. No shared-page writes.
"""
from itertools import combinations


def replay(events):
    holder, content = None, None
    pending, cancelled, done = {}, set(), set()
    for i,(op,k,t) in enumerate(events):
        if op == "cancel":
            cancelled.add(k)
        elif op == "grant":
            if pending:
                return i,"still in use"
            if holder is not None and holder not in cancelled:
                return i,"current owner"
            if k in cancelled:
                return i,"cancelled"
            holder = k
        elif op in ("read","write"):
            if k != holder or k in cancelled or t in pending or t in done:
                return i,"invalid launch"
            if op=="read" and content!=k:
                return i,"unpublished value"
            if any(a=="write" or op=="write" for a,_ in pending.values()):
                return i,"overlap"
            pending[t] = op,k
        elif op == "end":
            if t not in pending or pending[t][1]!=k:
                return i,"unknown completion"
            kind,_ = pending.pop(t)
            if kind=="write":
                content = k
            done.add(t)
        else:
            raise ValueError(op)
    return (len(events),"pending") if pending else None


def run():
    a,b = "A#1","A#2"
    before = [('grant',a,None),('write',a,0),('end',a,0),
              ('read',a,1),('read',a,2),('cancel',a,None)]
    releases = [('end',a,1),('end',a,2)]
    reuse = [('grant',b,None),('write',b,3),('end',b,3)]
    valid = 0
    for ends in [releases,releases[::-1]]:
        for pair in combinations(range(5),2):
            x,y = iter(ends), iter(reuse)
            order = [next(x if j in pair else y) for j in range(5)]
            good = replay(before+order) is None
            assert good == (pair==(0,1))
            valid += good
    print("two readers: valid",valid,"of 20")
    for seq in [before, before+releases[:1]+reuse, before+releases+reuse,
                before+releases+reuse+[releases[0]]]:
        print("replay",replay(seq))


if __name__=='__main__':
    run()
