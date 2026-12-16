"""Run the book examples. --write regenerates the text fixtures used by the lessons."""
from pathlib import Path
import argparse
import json

from core.big import evaluate, outcome, readback
from core.small import fill, split, trace
from core.terms import FAIL, LOOP, add, app, choice, fun, let, names, rec, show, subst, var, zero

ROOT = Path(__file__).resolve().parent
x, y, f, n = map(var, ("x", "y", "f", "n"))
sample = add(choice(True, add(1, 2), LOOP), add(3, 4))


def with_shadowing(body):
    return let("x", 2, let("f", fun("y", add(x, y)), let("x", 10, body)))


shadow = with_shadowing(app(f, 1))
maker = fun("x", fun("y", add(x, y)))
returned = app(maker, 2)
lexical = with_shadowing(app(f, x))
nested = with_shadowing(fun("z", app(f, add(x, var("z")))))
sum_to = rec("s", "n", choice(zero(n), 0, add(n, app(var("s"), add(n, -1)))))
spin = rec("s", "n", app(var("s"), n))
omega_fn = fun("x", app(x, x))
cases = {
    "sum": sample,
    "stuck": add(add(1, True), add(3, 4)),
    "error": add(1, add(2, FAIL)),
    "loop": add(choice(False, add(1, 2), LOOP), add(3, 4)),
    "strict": add(True, FAIL),
    "shadow": shadow,
    "argument": lexical,
    "returned": returned,
    "apply": app(returned, 5),
    "nested": nested,
    "nested-apply": app(nested, 1),
    "ignore": app(fun("x", 7), LOOP),
    "omega": app(omega_fn, omega_fn),
    "recursive": app(sum_to, 3),
    "spin": app(spin, 0),
}


def record(e):
    state, path = trace(e, limit=6)
    frames = []
    for t in path:
        context, part, result = split(t)
        row = dict(term=show(t), context=show(fill(context, "□")), focus=show(part),
                   result=None if result is None else show(result))
        frames.append(row)
        if result is not None and show(fill(context, result)) == show(t):
            # A witnessed cycle in the complete expression (no state in this language).
            state = "cycle"
            break
    return {"state": state, "frames": frames}


def scopes():
    closure = evaluate(fun("y", add(x, y)), {"x": 2})
    caller = {"f": closure, "x": 10}
    rows = {}
    for arg, program in ((1, shadow), (x, lexical)):
        for dynamic in (False, True):
            actual = evaluate(arg, caller)
            result = evaluate(app(f, arg), caller, dynamic=dynamic)
            base = caller if dynamic else closure.env
            assert result == evaluate(program, dynamic=dynamic) == base["x"] + actual
            label = ("dynamic" if dynamic else "lexical") + "-" + show(arg)
            rows[label] = dict(defined=closure.env["x"], caller=caller["x"],
                               x=base["x"], y=actual, result=result)
    return rows


def render():
    output = []
    for name, e in cases.items():
        state, path = trace(e)
        actual, answer = outcome(e)
        assert state == actual, name
        if state == "value":
            assert show(path[-1]) == show(answer)
        output.append(f"{name}: {show(e)}")
        output.extend("  -> " + show(t) for t in path[1:5 if state == "limit" else None])
        output.append("  small: " + state + "   big: " + actual +
                      (" " + show(answer) if answer is not None else ""))
    output.append(f"dynamic shadow: {evaluate(shadow, dynamic=True)}")
    output.append(f"dynamic argument: {evaluate(lexical, dynamic=True)}")
    closed = evaluate(returned)
    output.append(f"returned: {show(closed.code)} env={closed.env} -> {show(readback(closed))}")
    renamed = subst(fun("y", add(x, y)), {"x": y})
    output.append(f"substitution: {show(renamed)} free={sorted(names(renamed))}")
    return "\n".join(output) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--write", action="store_true")
    group.add_argument("--check", action="store_true")
    args = parser.parse_args()
    reports = {"traces.txt": render(), "scopes.json": json.dumps(scopes(), indent=2) + "\n", "walk.json": json.dumps(
        {k: record(cases[k]) for k in ("sum", "stuck", "error", "loop")},
        indent=2, ensure_ascii=False) + "\n"}
    for name, content in reports.items():
        if args.write:
            (ROOT / "results" / name).write_text(content, encoding="utf-8")
        if args.check and (ROOT / "results" / name).read_text(encoding="utf-8") != content:
            raise AssertionError(name)
    print(reports["traces.txt"], end="")
