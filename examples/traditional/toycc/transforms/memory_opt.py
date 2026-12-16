"""Chapter 15. A place has been bounds-checked. Its contents may still change."""
from toycc.transforms.scalar import substitute, total


def writers(module):
    """May-write summaries for this closed module. An absent body is opaque."""
    result, callees = set(), {name: set() for name in module}
    for name, ir in module.items():
        for code in ir.graph.values():
            for inst in code:
                if inst[0] == "store":
                    result.add(name)
                elif inst[0] == "invoke":
                    callees[name].add(inst[2])
    while True:
        old = result.copy()
        for name, targets in callees.items():
            if targets - module.keys() or targets & old:
                result.add(name)
        if result == old:
            return result


def locations(ir):
    return {i[1]: (i[2], i[3]) for code in ir.graph.values() for i in code
            if i[0] == "addr"}


def disjoint(p, q):
    # Unknown places may be copies or phi results. Two different views can overlap.
    return (p is not None and q is not None and p[0] == q[0]
            and type(p[1]) is type(q[1]) is int and p[1] != q[1])


def forward(ir, readonly=()):
    """A cached scalar is valid until a possible clobber. No cross-block guesses."""
    place, replace = locations(ir), {}
    for b, code in ir.graph.items():
        available, kept = {}, []
        for inst in code:
            op = inst[0]
            if op == "store":
                p = place.get(inst[1])
                available = {q: x for q, x in available.items() if disjoint(p, q)}
                if p is not None:
                    available[p] = inst[2]
            elif op == "load":
                _, v, address = inst
                p = place.get(address)
                if p in available:
                    replace[v] = available[p]
                    del ir.types[v]
                    continue
                if p is not None:
                    available[p] = v
            elif op == "invoke" and inst[2] not in readonly:
                available.clear()
            kept.append(inst)
        ir.graph[b] = kept
    substitute(ir, replace)


def dse(ir):
    """A later full overwrite must be reached before *any* observation, even failure."""
    place = locations(ir)
    for code in ir.graph.values():
        overwritten, kept = set(), []
        for inst in reversed(code):
            op = inst[0]
            if op == "store":
                p = place.get(inst[1])
                if p in overwritten:
                    continue
                if p is not None:
                    overwritten.add(p)
            elif op == "load":
                p = place.get(inst[2])
                overwritten = {q for q in overwritten if disjoint(p, q)}
            elif op != "call" and not total(inst):
                # Includes addr, potentially overflowing arithmetic and all invokes.
                overwritten.clear()
            kept.append(inst)
        code[:] = reversed(kept)
