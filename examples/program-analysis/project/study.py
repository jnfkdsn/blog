"""From better multiplication facts to proven checks. No generated-code timings."""
from itertools import product
from pathlib import Path
import sys

paths = sys.path.copy()
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"precision"))
try:
    from rules import Bits, Rule, combined
    from search import cases, count, sound
    from support import add, best, mul_rules
finally:
    sys.path[:] = paths

ONE = Bits(14,1)
LOW = Rule("low",(("p","t"),("q","s")))
END = [LOW,Rule("upper")]
PARTIAL = [Rule("add",("ab",)),Rule("interval")]
# A one in mask tests exactly one bit. A failed check is a visible outcome.
CLIENTS = [("even",0,1),("row",0,8),("next",1,8)]


def predict(a,b,method):
    if method=="old":
        return mul_rules(a,b)[2]
    if method=="ends":
        return combined(END,a,b)
    if method=="parts":
        return combined(PARTIAL,a,b)
    raise ValueError(method)


def transform(product_bits,offset):
    return product_bits if not offset else add(product_bits,ONE)


def discharge(bits,mask):
    return bits.zero & mask == mask


def deliver(z,mask,omit):
    if not omit and z & mask:
        return "reject"
    return z


def partition(always, removed):
    """Attribute missed proofs by program identity for the next client."""
    ends, parts, tight = (removed[k] for k in ("ends","parts","best-product"))
    # Check containment for this client. Counts alone would not justify subtraction.
    assert ends <= parts <= tight <= always
    rule = tight - parts
    representation = always - tight
    assert rule.isdisjoint(representation) and rule | representation == always - parts
    return rule, representation


def study():
    data = list(cases())
    plans = {m:[predict(a,b,m) for a,b,_ in data] for m in ("old","ends","parts")}
    plans["best-product"] = [goal for _,_,goal in data]
    for m,patterns in plans.items():
        print(m,"known",sum(count(t.zero|t.one) for t in patterns))
    def size(i):
        x,y,_ = data[i]
        return len(x.values())*len(y.values()),str(x),str(y)

    gains = {}
    for label,offset,mask in CLIENTS:
        rows = {m:[0,0] for m in plans}
        removed = {m:set() for m in plans}
        always, samples, dynamic, lost = set(),0,0,None
        for i,(a,b,_) in enumerate(data):
            values = [(x*y+offset)%16 for x,y in product(a.values(),b.values())]
            exact = best(values)
            all_pass = all((v & mask)==0 for v in values)
            if all_pass:
                always.add(i)
            dynamic += len(values)*all_pass
            samples += len(values)
            for m,table in plans.items():
                bits = transform(table[i],offset)
                assert sound(bits,exact)
                omit = discharge(bits,mask)
                assert not omit or all_pass
                if omit:
                    removed[m].add(i)
                rows[m][0] += omit
                rows[m][1] += len(values)*omit
                assert all(deliver(z,mask,omit)==deliver(z,mask,False) for z in values)
                if m=="best-product" and all_pass and not omit and lost is None:
                    lost = (str(a),str(b),sorted(set(values)),str(table[i]),str(bits))
        print(label,"programs",len(data),"runs",samples,"always pass",len(always),dynamic)
        for m,v in rows.items():
            print(" ",m,*v)
        more = removed["parts"] - removed["ends"]
        gains[label] = more
        fewer = removed["ends"] - removed["parts"]
        print("  parts vs ends: gained",len(more),"lost",len(fewer))
        if more:
            i = min(more)
            a,b,_ = data[i]
            print("  witness",a,b,"product",plans["ends"][i],plans["parts"][i])
        if lost:
            print("  lost between operations",lost)

        if label == "next":
            rule, representation = partition(always, removed)
            print("  missed",len(always - removed["parts"]),
                  "rule",len(rule),"representation",len(representation))
            for kind, group in (("rule",rule),("representation",representation)):
                i = min(group,key=size)
                a,b,goal = data[i]
                products = sorted({x*y%16 for x,y in product(a.values(),b.values())})
                print(" ",kind,a,b,products,"parts",plans["parts"][i],"best",goal)

    common = gains["row"] & gains["next"]
    print("row and next gains",len(common),"common")
    for label in ("row","next"):
        unique = gains[label] - common
        print(label,"only",len(unique))
        if unique:
            i = min(unique,key=size)
            a,b,_ = data[i]
            print("  example",a,b,sorted({x*y%16 for x,y in product(a.values(),b.values())}),
                  plans["ends"][i],plans["parts"][i])


if __name__=="__main__":
    study()
