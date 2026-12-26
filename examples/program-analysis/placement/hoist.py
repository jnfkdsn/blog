"""LICM for reducible toycc loops. The checked prefix rule is sufficient only."""
from support import (cfg, deepcopy, definition, dominance, uses, verify, build,
                     names, Function, total)


def loops(ir):
    dom, _, _ = dominance(ir.graph)
    blocks, pred, succ = cfg(ir.graph)
    result = {}
    for h in blocks:
        tails = {p for p in pred[h] if h in dom[p]}
        if not tails:
            continue
        inside, remaining = {h}, list(tails)
        while remaining:
            b = remaining.pop()
            if b not in inside:
                inside.add(b)
                remaining.extend(pred[b])
        entries = set(pred[h]) - inside
        exits = {(p, q) for p in inside for q in succ[p] if q not in inside}
        result[h] = (tails, inside, entries, exits)
    return result


def preheader(fn, ir, h):
    """Collect only the initial operands, not the values arriving on backedges."""
    _, _, entries, _ = loops(ir)[h]
    _, _, succ = cfg(ir.graph)
    if len(entries) == 1 and len(succ[next(iter(entries))]) == 1:
        return next(iter(entries))
    if not entries:
        raise ValueError("need an external predecessor")
    fresh = names(ir)
    b = fresh("Pre")
    ir.graph[b] = [("jump", h)]
    ir.phis[b] = {}
    for p in sorted(entries):
        op = ir.graph[p][-1]
        i = 2 if op[0] == "br" else 1
        ir.graph[p][-1] = op[:i] + tuple(b if s == h else s for s in op[i:])
    for v, args in ir.phis[h].items():
        initial = {p: args.pop(p) for p in sorted(entries)}
        if len(entries) == 1:
            args[b] = next(iter(initial.values()))
        else:
            key = fresh("init")
            ir.types[key] = ir.types[v]
            ir.phis[b][key] = initial
            args[b] = key
    verify(fn, ir)
    return b


def move(fn, source, h, *, fault=None):
    """Admit pure total instructions and an uninterrupted header prefix.
    The two optional faults intentionally remove one guard apiece.
    """
    if fault not in (None, "speculate", "alias"):
        raise ValueError("unknown control")
    verify(fn, source)
    ir = deepcopy(source)
    pre = preheader(fn, ir, h)
    _, inside, _, _ = loops(ir)[h]
    order = [h] + sorted(inside - {h})
    local = {v for b in inside for v in ir.phis[b]}
    local.update(definition(op) for b in inside for op in ir.graph[b] if definition(op))
    writes = any(op[0] in ("store", "invoke") for b in inside for op in ir.graph[b])
    waves = []
    while True:
        changes = []
        for b in order:
            keep = []
            for op in ir.graph[b]:
                prefix = b == h and not keep
                stable = not (uses(op) & local)
                if op[0] == "load":
                    allowed = not writes or fault == "alias"
                elif op[0] in ("set", "lt", "mul", "add", "sub", "addr"):
                    allowed = total(op) or prefix or fault == "speculate"
                else:
                    allowed = False
                if stable and allowed:
                    ir.graph[pre].insert(-1, op)
                    changes.append((b, op[1]))
                else:
                    keep.append(op)
            ir.graph[b] = keep
        if not changes:
            break
        local.difference_update(v for _, v in changes)
        waves.append(changes)
    verify(fn, ir)
    return ir, pre, waves


def two_latches():
    fn = Function({
        "A": [("br", "v0", "D", "E")],
        "D": [("set", "i", 0), ("jump", "H")],
        "E": [("set", "i", 1), ("jump", "H")],
        "H": [("lt", "more", "i", "v1"), ("br", "more", "B", "Z")],
        "B": [("add", "x", "v2", 0), ("lt", "small", "x", 8),
              ("br", "small", "L", "R")],
        "L": [("call", "p", "i"), ("add", "i", "i", 1), ("jump", "H")],
        "R": [("add", "i", "i", 1), ("call", "q", "i"), ("jump", "H")],
        "Z": [("ret", "i")],
    }, {"v0": "bool", "v1": "i32", "v2": "i32"}, "i32")
    return fn, build(fn)


def rotated(write=False):
    """Explicitly guarded read. addr is the first operation of the loop."""
    body = [("addr", "p", "v1", 0), ("load", "x", "p"), ("call", "y", "x")]
    params = {"v0": "i32", "v1": "[i32]"}
    if write:
        params["v2"] = "[i32]"
        body += [("addr", "q", "v2", 0), ("store", "q", "i")]
    fn = Function({
        "A": [("set", "i", 0), ("lt", "first", "i", "v0"), ("br", "first", "B", "Z")],
        "B": body + [("add", "i", "i", 1), ("lt", "more", "i", "v0"),
                     ("br", "more", "B", "Z")],
        "Z": [("ret", "i")],
    }, params, "i32")
    return fn, build(fn)
