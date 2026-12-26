"""Place a checked addition on missing paths in a restricted join shape."""
from support import (Function, cfg, build, deepcopy, verify, names, split)


def critical():
    # A partially available x+1 plus an independent, already live phi at J.
    fn = Function({
        "A": [("br", "v0", "L", "R")],
        "L": [("add", "a", "v1", 1), ("call", "p", "a"), ("set", "mark", 1), ("jump", "J")],
        "R": [("call", "q", "v1"), ("set", "mark", 2), ("br", "v2", "J", "Z")],
        "J": [("add", "v", "v1", 1), ("call", "u", "mark"), ("ret", "v")],
        "Z": [("ret", -1)],
    }, {"v0": "bool", "v1": "i32", "v2": "bool"}, "i32")
    return fn, build(fn)


def complete(fn, source, join, *, fault=None):
    """Only the first add of the join, operating on parameters and literals.

    'before' moves a checked add across prior effects. 'both' executes on a
    bypass too. Both faults are deliberate negative controls, never defaults.
    """
    verify(fn, source)
    ir = deepcopy(source)
    _, pred, succ = cfg(ir.graph)
    inst = ir.graph[join][0]
    if (inst[0] != "add" or len(pred[join]) < 2 or
            any(isinstance(v, str) and v not in fn.params for v in inst[2:])):
        raise ValueError("need a join starting with add of stable operands")
    if fault not in (None, "before", "both"):
        raise ValueError("unknown control")
    fresh = names(ir)
    ready = {}
    for p in pred[join]:
        for op in ir.graph[p]:
            if op[0] == "add" and op[2:] == inst[2:]:
                ready[p] = op[1]
                break
    if not ready:
        return ir
    for p in pred[join]:
        if p in ready:
            continue
        loc = p
        if len(succ[p]) > 1 and fault != "both":
            loc = fresh(p + "_" + join)
            split(ir, p, join, loc)
        v = fresh("extra")
        ir.types[v] = ir.types[inst[1]]
        ir.graph[loc].insert(0 if fault == "before" else -1, ("add", v, *inst[2:]))
        ready[loc] = v
    ir.graph[join].pop(0)
    ir.phis[join][inst[1]] = ready
    verify(fn, ir)
    return ir
