"""Reproduce the chapter 3–4 examples and the data for the interactive figures."""
import argparse
import json
from pathlib import Path

from core.big import Closure
from core.terms import FAIL, LOOP, add, app, choice, fun, let, var
from core.effects import Loc, UNIT, checked, emit, evaluate, get, handle, put, raise_, ref, seq
from core.frames import execute

p, q, x, k = map(var, ("p", "q", "x", "k"))


def sharing(copy=False):
    return let("p", ref(2),
               let("read", fun("u", get(p)),
                   let("q", ref(get(p)) if copy else p,
                       let("p", ref(10), seq(put(q, 7), add(app(var("read"), 0), get(p)))))))


def count(separate=False, where="make"):
    """Allocate once outside make, per make, or on each counter call."""
    if where not in {"outer", "make", "call"}:
        raise ValueError(where)

    def allocate(level, body):
        return let("p", ref(0), body) if level == where else body

    increment = seq(put(p, add(get(p), 1)), get(p))
    counter = fun("z", allocate("call", increment))
    make = fun("u", allocate("make", counter))
    total = add(app(var("f"), 0), app(var("g"), 0))
    calls = let("f", app(var("make"), 0),
                let("g", app(var("make"), 0) if separate else var("f"), total))
    return allocate("outer", let("make", make, calls))


def reorder(alias, reverse):
    operations = [put(p, 4), put(q, 7)]
    if reverse:
        operations.reverse()
    return let("p", ref(0), let("q", p if alias else ref(0),
               seq(operations[0], seq(operations[1], add(get(p), get(q))))))


def rescue():
    body = seq(put(p, 7), seq(emit(get(p)), emit(add(raise_(2), emit(9)))))
    return let("p", ref(0), handle(body, "k", add(get(p), k)))


def overflow(early=False):
    risk = checked(2147483647, 1)
    return (let("x", risk, choice(False, x, 5)) if early else choice(False, risk, 5))


def delayed():
    return let("p", ref(1), put(seq(put(p, 2), p), add(get(p), 3)))


def cycles():
    body = fun("u", app(get(p), var("u")))
    return let("p", ref(fun("u", 0)), seq(put(p, body), app(get(p), 0)))


cases = {
    "share": sharing(), "copy": sharing(True),
    "target": delayed(),
    "left": let("p", ref(2), add(get(p), seq(put(p, 7), get(p)))),
    "right": let("p", ref(2), add(seq(put(p, 7), get(p)), get(p))),
    "argument": let("p", ref(2), let("read", fun("u", get(p)), app(var("read"), put(p, 9)))),
    "outer-one": count(False, "outer"), "outer-two": count(True, "outer"),
    "one": count(), "two": count(True),
    "call-one": count(False, "call"), "call-two": count(True, "call"),
    "ref-ref": ref(ref(2)),
    "rescue": rescue(),
    "nested": handle(handle(raise_(2), "k", raise_(add(k, 1))), "x", add(x, 10)),
    "escape": handle(let("f", fun("u", raise_(7)), app(var("f"), 0)), "k", k),
    "late": app(handle(fun("u", raise_(7)), "k", fun("u", 0)), 0),
    "scope": let("x", 3, handle(let("x", 50, raise_(2)), "k", add(x, k))),
    "guard": overflow(), "early": overflow(True),
    "fail": handle(seq(emit(3), FAIL), "k", 0),
    "right-raise": handle(add(True, raise_(2)), "k", k),
    "stuck": handle(add(True, 1), "k", k),
    "right-fail": handle(add(True, FAIL), "k", k),
    "prefix": seq(emit(3), LOOP),
    "lost": seq(LOOP, emit(3)),
    "cycle": cycles(),
    **{f"writes-{int(a)}-{int(r)}": reorder(a, r) for a in (False, True) for r in (False, True)}
}


def simple(v):
    if isinstance(v, Loc):
        return "L" + str(v.number)
    if isinstance(v, Closure):
        return "closure"
    if v == UNIT:
        return "()"
    return v


def observations():
    results, ui = [], {}
    for label, t in cases.items():
        a, b = evaluate(t), execute(t, record=label in {"share", "copy", "rescue"})
        if (a.status, repr(a.value), repr(a.store), a.events) != (b.status, repr(b.value), repr(b.store), b.events):
            raise AssertionError((label, a, b))
        results.append(f"{label}: {a.status} {simple(a.value)}  "
                       f"cells={[simple(v) for v in a.store.values()]}  events={a.events}")
        if label in ("share", "copy"):
            before = next(s for _, _, _, s, _ in b.trace if len(s) == len(a.store))
            ui[label] = dict(old=list(before.values()), new=list(a.store.values()),
                             target=next(i for i in range(len(before)) if before[Loc(i)] != a.store[Loc(i)]), value=a.value)
        if label == "rescue":
            frames = [list(stack) for mode, _, stack, _, _ in b.trace if mode == "throw"]
            ui[label] = dict(frames=frames, value=a.value, events=a.events, cell=a.store[Loc(0)])
    return "\n".join(results) + "\n", json.dumps(ui, indent=2) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--write", action="store_true")
    group.add_argument("--check", action="store_true")
    group.add_argument("--trace", choices=cases)
    args = parser.parse_args()
    if args.trace:
        run = execute(cases[args.trace], record=True, budget=100)
        for mode, focus, frames, cells, events in run.trace:
            print(mode, simple(focus), "frames", list(frames),
                  "cells", [simple(v) for v in cells.values()], "events", list(events))
        print(run.status, simple(run.value))
        return
    outputs = observations()
    print(outputs[0], end="")
    for name, data in zip(("effects.txt", "effects.json"), outputs):
        file = Path(__file__).with_name("results") / name
        if args.write:
            file.write_text(data, encoding="utf-8")
        elif args.check and file.read_text(encoding="utf-8") != data:
            raise SystemExit("fixture differs: " + name)


if __name__ == "__main__":
    main()
