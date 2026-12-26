"""Run from this directory. Only the demonstration graphs are supplied."""
from argparse import ArgumentParser
from support import examples, execute, dump, HI, View
from sites import Plan, shapes, trial
import edges
import lazy
import factored
import hoist
import strength


def group(xs):
    return " ".join(sorted(xs)) or "-"


def show(label, ir, args):
    result, freq, path = execute(ir, *args)
    counts = " ".join(f"{k}={freq[k]}" for k in ("add", "mul", "lt", "addr", "load") if freq[k])
    print(f"{label:10} {result}  {counts or '-'}")
    print("  path", *path)


def edges_run():
    fns, irs = examples()
    for name in ("siblings", "partial"):
        print(name)
        fn, ir = fns[name], irs[name]
        out = edges.complete(fn, ir, "B3")
        dump(out)
        for args in ((True, 8), (False, HI)):
            show("source", ir, args)
            show("complete", out, args)
            if name == "partial":
                show("before", edges.complete(fn, ir, "B3", fault="before"), args)
    fn, ir = edges.critical()
    out = edges.complete(fn, ir, "J")
    print("critical")
    dump(out)
    args = (False, HI, False)
    show("source", ir, args)
    show("split", out, args)
    show("both", edges.complete(fn, ir, "J", fault="both"), args)


def placement(sparse):
    for name, g in shapes().items():
        print("==", name)
        old = Plan(set(), set()).prepare(g)
        if sparse:
            plan, facts, incoming, reloads = factored.solve(g)
            for j, operands in sorted(incoming.items()):
                print("Phi", j, "   ".join(f"{p}: {u or '-'} / {v or '-'}"
                                         for p, (u, v) in sorted(operands.items())))
            print("reloads", sorted(reloads.items()))
        else:
            plan, facts, trace = lazy.solve(g)
            for k, changes in trace.items():
                print(k, "changes", " | ".join(group(xs) for xs in changes) or "-")
        for key, values in facts.items():
            print(key, group(values))
        print("save", group(plan.save), " replace", group(plan.replace))
        new = plan.prepare(g)
        dump(new)
        cases = [(8, True, False, 2), (8, False, True, 0), (8, False, False, 3)]
        if name == "bypass":
            cases.append((8, True, True, 0))
        for args in cases:
            r, before, path = trial(old, *args)
            other, after, _ = trial(new, *args)
            assert r == other
            print(args, "->", r[:2], "  adds", before, "->", after, "  path", *path)
        if name == "bypass":
            # This has valid reloads, yet adds work on R -> J -> Z.
            extra = Plan({"L", "RJ"}, {"L", "U"}).prepare(g)
            for args in [(8, True, True, 0), (8, False, False, 0)]:
                r, c, _ = trial(new, *args)
                other, d, _ = trial(extra, *args)
                assert r == other
                print("compare optimal / speculative", args, r[:2], c, d)
        if name == "relay" and sparse:
            # Keeping just the directly seeded J has no consumer after M.
            # Finalization drops J too. Compare the resulting plan.
            args = (8, False, False, 0)
            r, c, _ = trial(new, *args)
            other, d, _ = trial(direct_only(g, incoming), *args)
            assert r == other
            print("compare propagated / direct only", args, r[:2], c, d)


def direct_only(g, incoming):
    """One deliberate omission for relay. Both merges are down-safe there."""
    from support import dominance
    _, parent, _ = dominance(g.code)
    selected = {j for j, values in incoming.items() if any(real for _, real in values.values())}
    fill = {p for j in selected for p, (origin, real) in incoming[j].items()
            if real is None and origin not in selected}
    plan, _ = factored.finalize(g, parent, set(incoming), selected, fill)
    return plan.prepare(g)


def motion():
    fn, ir = hoist.two_latches()
    out, pre, waves = hoist.move(fn, ir, "H")
    print("two latches", pre, waves)
    dump(out)
    show("source", ir, (True, 3, 6))
    show("moved", out, (True, 3, 6))
    fns, irs = examples()
    for key, x in [("ordered", HI), ("access", View([], 0, 0))]:
        src = irs[key]
        print(key)
        new = hoist.move(fns[key], src, "B1")[0]
        bad = hoist.move(fns[key], src, "B1", fault="speculate")[0]
        for n in (0, 1):
            print("n =", n)
            for label, body in [("source", src), ("moved", new), ("speculate", bad)]:
                show(label, body, (n, x))
    a = View([7], 0, 1)
    for write in [False, True]:
        fn, src = hoist.rotated(write)
        out, pre, waves = hoist.move(fn, src, "B")
        print("guarded loop, write =", write, pre, waves)
        dump(out)
        args = (3, a, a) if write else (3, a)
        show("source", src, args)
        show("moved", out, args)
        if write:
            show("alias", hoist.move(fn, src, "B", fault="alias")[0], args)


def induction():
    fns, irs = examples()
    top = (HI - 1)//3
    for fn, src, cases in [
            (fns["stride"], irs["stride"], [(0, 4), (HI, HI), (top, top+1),
                                            (top, top+2), (-715827883, -715827882)]),
            (*strength.source_with_exit(), [(2, 5, 3), (2, 5, 9), (5, 5, 9)])]:
        best = strength.reduce(fn, src)
        dump(best)
        for args in cases:
            print("input", args)
            show("source", src, args)
            show("guarded", best, args)
            for fault in ("first", "last", "stale"):
                bad = strength.reduce(fn, src, fault=fault)
                if execute(bad, *args)[0] != execute(src, *args)[0]:
                    show(fault, bad, args)


if __name__ == "__main__":
    modes = {"edges": edges_run, "lazy": lambda: placement(False),
             "sparse": lambda: placement(True), "hoist": motion, "stride": induction}
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("demo", choices=modes)
    modes[parser.parse_args().demo]()
