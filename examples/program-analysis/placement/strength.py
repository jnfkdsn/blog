"""Strength reduction for a checked ascending i32 loop with unit step."""
from support import Function, build, verify, HI


def source_with_exit(a=3, b=1):
    """Break after observing the old i. The regular exit sees the next i."""
    fn = Function({
        "A": [("set", "i", "v0"), ("jump", "H")],
        "H": [("lt", "more", "i", "v1"), ("br", "more", "B", "R")],
        "B": [("mul", "m", a, "i"), ("add", "v", "m", b), ("call", "x", "v"),
              ("lt", "keep", "i", "v2"), ("br", "keep", "N", "R")],
        "N": [("add", "i", "i", 1), ("jump", "H")],
        "R": [("ret", "i")],
    }, {"v0": "i32", "v1": "i32", "v2": "i32"}, "i32")
    return fn, build(fn)


def match(fn, ir):
    """Recognize both closed shapes by def-use and control, not by block numbers."""
    verify(fn, ir)
    g = ir.graph
    stop = len(fn.params) == 3
    want = {"v0": "i32", "v1": "i32"}
    if stop:
        want["v2"] = "i32"
    if fn.params != want or fn.result != "i32":
        raise ValueError("expected (start, n[, stop])")
    try:
        init, jump = g["A"]
        h = jump[1]
        (i,) = ir.phis[h]
        cond, branch = g[h]
        body, end = branch[2:]
        if stop:
            mul, add, call, test, early = g[body]
            tail = early[2]
            inc, back = g[tail]
            last = inc
        else:
            mul, add, call, inc, last, back = g[body]
            tail = body
        a, b = mul[2], add[3]
        if not (type(a) is int and 0 < a <= HI and type(b) is int and 0 <= b <= HI):
            raise ValueError("need positive scale and nonnegative offset")
        # Matching a literal 1 must not silently accept the Boolean True.
        ok = (len(g) == 4 + stop and not any(ir.phis[k] for k in g if k != h)
              and init == ("set", init[1], "v0") and jump == ("jump", h)
              and ir.phis[h][i] == {"A": init[1], tail: last[1]}
              and cond == ("lt", cond[1], i, "v1")
              and branch == ("br", cond[1], body, end)
              and mul == ("mul", mul[1], a, i) and add == ("add", add[1], mul[1], b)
              and call == ("call", call[1], add[1])
              and (not stop or (test == ("lt", test[1], i, "v2")
                                and early == ("br", test[1], tail, end)))
              and inc == ("add", inc[1], i, 1) and type(inc[3]) is int
              and (stop or last == ("set", last[1], inc[1]))
              and back == ("jump", h) and g[end] == [("ret", i)])
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError("unsupported recurrence") from exc
    if not ok:
        raise ValueError("unsupported recurrence")
    return a, b, stop


def reduce(fn, ir, *, fault=None):
    """Create guarded initial and next uses. Construct all phis from the new CFG."""
    if fault not in (None, "first", "last", "stale"):
        raise ValueError("unknown control")
    a, b, stop = match(fn, ir)
    initial = [("mul", "m", a, "i"), ("add", "v", "m", b)]
    step = [("add", "v", "v", a)]
    body = [("call", "x", "v")]
    if stop:
        body += [("lt", "keep", "i", "v2"), ("br", "keep", "N", "R")]
    else:
        body += [("jump", "N")]
    blocks = {
        "A": [("set", "i", "v0")] + (initial if fault == "first" else [])
             + [("lt", "first", "i", "v1"), ("br", "first", "I", "R")],
        "I": ([] if fault == "first" else initial) + [("jump", "B")],
        "B": body,
        "N": [("add", "j", "i", 1)] + (step if fault == "last" else [])
             + [("lt", "more", "j", "v1"), ("br", "more", "S", "X")],
        "S": [("set", "i", "j")] + ([] if fault == "last" else step) + [("jump", "B")],
        "X": ([] if fault == "stale" else [("set", "i", "j")]) + [("jump", "R")],
        "R": [("ret", "i")],
    }
    edited = build(Function(blocks, fn.params, "i32"))
    verify(fn, edited)
    return edited
