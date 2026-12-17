"""Run the type judgments, unification traces and typed reductions in chapters 5–7."""
import argparse
import json
from pathlib import Path

from core.effects import UNIT, evaluate, get, put, ref, seq
from core.frames import execute
from core.inference import Infer, TV, apply, bind, erase_let, unifier
from core.terms import add, app, choice, fun, var
from core.typed_steps import observe, show
from core.typing_rules import (
    INT, BOOL, TypingError, ann, arrow, check, fst, lam, pair, pretty, product, ref_type, snd, synth,
)

x, f, y, ident, p = map(var, ("x", "f", "y", "id", "p"))
identity = fun("x", x)
twice = fun("f", fun("x", app(f, app(f, x))))
uses = pair(app(ident, 0), app(ident, True))
poly = bind("id", identity, uses)
maker = fun("x", fun("y", pair(x, y)))
partials = bind("mk", maker, pair(app(var("mk"), 0), app(var("mk"), True)))
outer = fun("f", bind("y", app(f, 0), pair(add(y, 1), choice(y, 2, 3))))
unsafe = bind("p", ref(identity),
              seq(put(p, fun("x", add(x, 1))), app(get(p), True)))


def factory(alias=False):
    make = var("make")
    q = var("q")
    second = p if alias else app(make, UNIT)
    body = seq(put(p, fun("x", add(x, 1))), app(get(q), True))
    return bind("make", fun("u", ref(identity)),
                bind("p", app(make, UNIT), bind("q", second, body)))


heap = app(lam("p", ref_type(ref_type(INT)), seq(put(p, ref(7)), get(get(p)))), ref(ref(2)))
beta = app(lam("p", product(INT, BOOL), add(fst(p), 1)), pair(add(1, 2), True))


def checking():
    sample = app(lam("f", arrow(INT, INT), app(f, 2)), identity)
    for name, e in [("application", sample), ("dead", choice(True, 7, add(1, False))),
                    ("bare", identity), ("ascribed", ann(identity, arrow(BOOL, BOOL))),
                    ("left", app(identity, 2)),
                    ("annotated function", app(ann(identity, arrow(INT, INT)), 2)),
                    ("annotated call", ann(app(identity, 2), INT))]:
        try:
            print(name, pretty(synth(e)))
        except TypingError as err:
            print(name, "rejected:", err)
    check(identity, arrow(INT, INT))
    print("checked against Int -> Int")


def inference(term, *, restrict=True):
    w = Infer(restrict=restrict)
    try:
        t = w.infer(term)
        last = "result " + pretty(t)
    except TypingError as err:
        last = "rejected: " + str(err)
    return [*w.log, last]


def refs():
    for mode in True, False:
        print("value restriction" if mode else "unrestricted generalization (unsound)")
        print(*inference(unsafe, restrict=mode), sep="\n")
    print("running the erased term independently of type checking")
    for run in evaluate, execute:
        print(run.__name__, run(erase_let(unsafe)).status)


def factories():
    for alias in (False, True):
        term = factory(alias)
        print("q = p" if alias else "q = make ()")
        print(*inference(term), sep="\n")
        r = execute(erase_let(term))
        print("execute", r.status, r.value, "cells", len(r.store))


def iteration(a, update, initial, extra=False):
    """Instantiate the same open type annotation a at a concrete type."""
    body = app(f, app(f, x))
    if extra:
        body = app(lam("w", a, body), app(f, x))
    m = lam("f", arrow(a, a), lam("x", a, body))
    return app(app(m, update), initial)


def iterates():
    z = var("z")
    ints = product(INT, INT)
    pure = [
        ("Int", INT, lam("z", INT, add(z, 1)), 0),
        ("Bool", BOOL, lam("z", BOOL, choice(z, False, True)), True),
        ("Int * Int", ints, lam("z", ints, pair(snd(z), add(fst(z), snd(z)))), pair(0, 1)),
    ]
    count = lam("z", INT, seq(put(p, add(get(p), 1)), add(z, 1)))
    for extra in (False, True):
        label = "discard" if extra else "twice"
        for name, a, update, initial in pure:
            yield label, name, iteration(a, update, initial, extra)
        run = iteration(INT, count, 0, extra)
        # Pair evaluation is left to right. Read the counter after evaluating run.
        yield label, "result * calls", app(lam("p", ref_type(INT), pair(run, get(p))), ref(0))


def states(term):
    return [dict(rule=rule, term=show(e), result=pretty(synth(e, store=sigma)),
                 cells=[[show(l), show(v), pretty(sigma[l])] for l, v in mem.items()])
            for rule, e, mem, sigma in observe(term)]


def twice_steps():
    # Solve both equations at once as equality between two product types.
    a, b, c, d = variables = tuple(map(TV, range(4)))
    candidate = arrow(a, arrow(b, d))
    snapshots = [{}]
    unifier(product(a, a), product(arrow(b, c), arrow(c, d)), snapshot=snapshots.append)
    return [dict(images=[pretty(apply(s, v)) for v in variables],
                 candidate=pretty(apply(s, candidate))) for s in snapshots]


def records():
    return json.dumps({"twice": twice_steps(), "heap": states(heap)},
                      ensure_ascii=False, indent=2) + "\n"


def main():
    terms = dict(twice=twice, poly=poly, partials=partials, outer=outer, self=fun("x", app(x, x)),
                 mono=app(fun("id", uses), identity))
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("example", nargs="?", choices=["check", "beta", "heap", "refs", "factory", "iterate", *terms])
    group.add_argument("--check", action="store_true", help="compare the saved figures")
    group.add_argument("--write", action="store_true", help="update the saved figures")
    args = parser.parse_args()
    case = args.example
    if case == "check":
        checking()
    elif case in terms:
        # The pure chapter 6 examples use unrestricted let, even for applications.
        print(*inference(terms[case], restrict=False), sep="\n")
    elif case in ("heap", "beta"):
        for row in states(heap if case == "heap" else beta):
            print(row["rule"], row["term"], ":", row["result"], row["cells"])
    elif case == "iterate":
        for label, name, e in iterates():
            print(label, name, states(e)[-1]["term"])
    elif case == "factory":
        factories()
    elif case == "refs":
        refs()
    else:
        path = Path(__file__).with_name("results") / "types.json"
        if args.write:
            path.write_text(records(), encoding="utf-8")
        elif path.read_text(encoding="utf-8") != records():
            raise SystemExit("unification or store trace differs from results/types.json")
        else:
            print("type traces OK")


if __name__ == "__main__":
    main()
