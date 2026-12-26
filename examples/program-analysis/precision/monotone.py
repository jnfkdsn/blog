"""Check a separate obligation: input refinement cannot lose output bits."""
from search import cases, certify, grammar, sound, stages
from rules import Bits, UNKNOWN, W, combined


def covers(data, outputs):
    """One edge replaces an unknown with a fixed digit in either operand."""
    checked = 0
    for a,b,_ in data:
        for k, x in enumerate((a,b)):
            for bit in (1 << i for i in range(W)):
                if (x.zero | x.one) & bit:
                    continue
                for tighter in (Bits(x.zero|bit,x.one), Bits(x.zero,x.one|bit)):
                    pair = (a,tighter) if k else (tighter,b)
                    checked += 1
                    if not sound(outputs[a,b], outputs[pair]):
                        return checked, (a,b,*pair,outputs[a,b],outputs[pair])
    return checked, None


def brittle(a,b):
    # Sound on all inputs but stops promising zeros when more bits become known.
    return Bits(3,0) if a == Bits(3,0) else UNKNOWN


def report():
    data = list(cases())
    bank = certify(data, grammar())
    for label, _, chosen, _ in stages(bank):
        checked, issue = covers(data, {(a,b): combined(chosen,a,b) for a,b,_ in data})
        print(label, checked, "counterexample", issue)
    assert all(sound(brittle(a,b), goal) for a,b,goal in data)
    _, issue = covers(data, {(a,b): brittle(a,b) for a,b,_ in data})
    print("brittle sound on all inputs; first failed refinement", *issue)


if __name__ == "__main__":
    report()
