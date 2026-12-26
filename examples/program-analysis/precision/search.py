"""Generate, refute, verify, then choose complementary transformers."""
from dataclasses import dataclass
from itertools import product
from rules import Rule, grammar, combined, W, MASK
from support import families, best, mul_rules


def count(x):
    return bin(x).count("1")


def cases():
    words = families(W)
    concrete = {w: w.values() for w in words}
    for a, b in product(words, repeat=2):
        yield a, b, best(((x*y) & MASK for x in concrete[a] for y in concrete[b]), W)


def sound(result, goal):
    # Every bit promised by result must be shared by all concrete products.
    return not (result.zero & ~goal.zero or result.one & ~goal.one)


def failure(data, rule, i):
    a, b, goal = data[i]
    result = rule(a,b)
    for x, y in product(a.values(), b.values()):
        z = (x*y) & MASK
        if z & result.zero or z & result.one != result.one:
            return (str(a), str(b), str(result), x, y, z, str(goal))
    raise AssertionError("unsoundness must have a witness")


@dataclass
class Bank:
    hits: dict
    rejected: dict
    probes: list
    tested: int = 0


def certify(data, rules, *, reuse=True):
    """Recycle failed abstract inputs, still check each survivor on all pairs."""
    bank = Bank({}, {}, [])
    for rule in rules:
        for i in bank.probes:
            a, b, goal = data[i]
            bank.tested += 1
            if not sound(rule(a,b), goal):
                bank.rejected[rule] = i
                break
        else:
            coverage = bytearray()
            for i,(a,b,goal) in enumerate(data):
                bank.tested += 1
                out = rule(a,b)
                if not sound(out, goal):
                    if reuse:
                        bank.probes.append(i)
                    bank.rejected[rule] = i
                    break
                # One byte per input pair. Bit j records a certified output bit.
                coverage.append(out.zero | out.one)
            else:
                bank.hits[rule] = int.from_bytes(coverage, "little")
    return bank


def union(hits, rules):
    total = 0
    for rule in rules:
        total |= hits[rule]
    return total


def select(hits):
    """Ties follow grammar order. Stop only when the union cannot grow."""
    result, earned, steps = [], 0, []
    while True:
        choice = max(hits, key=lambda r: count(hits[r] & ~earned), default=None)
        if choice is None:
            break
        gain = count(hits[choice] & ~earned)
        if not gain:
            break
        earned |= hits[choice]
        result.append(choice)
        steps.append((str(choice), count(hits[choice]), gain, count(earned)))
    for rule in result[:]:
        others = [r for r in result if r != rule]
        if union(hits, others) == earned:
            result.remove(rule)
    return result, steps


def score(data, apply):
    bits, exact = 0, 0
    for a, b, goal in data:
        out = apply(a,b)
        if not sound(out, goal):
            raise AssertionError((a,b,out,goal))
        bits += count(out.zero | out.one)
        exact += out == goal
    return bits, exact


def compare(data, chosen):
    total = count_better = 0
    witnesses = {}
    for a, b, goal in data:
        old = mul_rules(a,b)[2]
        result = combined(chosen, a, b)
        if not sound(result, goal):
            raise AssertionError((a,b,result,goal))
        total += result != goal
        if result.meet(old) == result and old != result:
            count_better += 1
            witnesses.setdefault("improves", (a,b,old,result,goal))
        if result != goal:
            witnesses.setdefault("gap", (a,b,old,result,goal))
    print("improves old", count_better, "not best", total)
    for label, vals in witnesses.items():
        print(label, *vals)


def stages(bank):
    for name, ops in (("ends", {"low","upper"}),
                      ("guards", {"low","upper","interval","shift"}),
                      ("products", {"low","upper","interval","shift","add"})):
        hits = {r:m for r,m in bank.hits.items() if r.op in ops}
        kept, steps = select(hits)
        yield name, hits, kept, steps


def report():
    data = list(cases())
    rules = list(grammar())
    bank = certify(data, rules)
    print("pairs", len(data), "rules", len(rules), "safe", len(bank.hits),
          "rejected", len(bank.rejected), "probes", len(bank.probes))
    plain = certify(data, rules, reuse=False)
    assert plain.hits == bank.hits and plain.rejected.keys() == bank.rejected.keys()
    print("checks", bank.tested, "early exit alone", plain.tested, "full rectangle", len(data)*len(rules))
    for rule in (Rule("low", (("p","q"),("p","q"))), Rule("shift", ("ab",1,"min"))):
        print("fails", str(rule), *failure(data, rule, bank.rejected[rule]))
    print("old low + high", *score(data, lambda a,b: mul_rules(a,b)[2]))
    for label, hits, chosen, steps in stages(bank):
        print(label, "safe", len(hits))
        for name, single, added, total in steps:
            print("step", name, "single", single, "added", added, "total", total)
        print("kept", *(str(r) for r in chosen), sep=" | ")
        print("union all safe", count(union(hits, hits)))
        print("selected", *score(data, lambda a,b: combined(chosen,a,b)))
    print("best", sum(count(goal.zero | goal.one) for _,_,goal in data), len(data))
    compare(data, chosen)
    add_only, band = Rule("add", ("ab",)), Rule("interval")
    for a,b,goal in data:
        one, two = add_only(a,b), band(a,b)
        if one.meet(two) != one:
            print("extra", a, b, one, two, goal)
    swapped = Rule("add", ("ba",))
    different = 0
    for a, b, goal in data:
        left, right, high = add_only(a,b), swapped(a,b), band(a,b)
        if left != right:
            print("swap", a, b, left, right, high)
            different += 1
        assert left.meet(high) == right.meet(high) == left.meet(right)
    print("different orientations", different, "identical pairwise meets", len(data))


if __name__ == "__main__":
    report()
