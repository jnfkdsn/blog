"""Two deliberately separate GVN algorithms. A separate version check handles loads."""
from copy import deepcopy
from common import cfg, definition, dominance, operands, substitute, verify
from control import has_cycle

OPS = {"add", "sub", "mul", "lt"}


def literal(x):
    return ("literal", type(x).__name__, x)


def expression(op, ty, args):
    if op in {"add", "mul"}:
        args = sorted(args)
    return ("checked-i32", op, ty, tuple(args))


def dag(fn, ir, *, merge=False, local=False):
    if has_cycle(ir.graph):
        raise ValueError("use refinement for loops")
    edited = deepcopy(ir)
    _, pred, succ = cfg(ir.graph)
    _, parent, _ = dominance(ir.graph)
    numbers = {x: ("name", x) for x in ir.types}
    intern, available, replace, log = {}, {}, {}, []

    def number(x):
        return numbers[x] if isinstance(x, str) else literal(x)

    # Topological order gives every predecessor's table at the join.
    degree = {b: len(pred[b]) for b in pred}
    queue = ["A"]
    for b in queue:
        for s in succ[b]:
            degree[s] -= 1
            if not degree[s]:
                queue.append(s)
        table = {} if local or b == "A" else available[parent[b]].copy()
        kept = []
        for inst in ir.graph[b]:
            op, v = inst[0], definition(inst)
            if op == "set":
                numbers[v] = number(inst[2])
            if op not in OPS:
                kept.append(inst)
                continue
            key = expression(op, ir.types[v], [number(x) for x in operands(inst)])
            numbers[v] = ("expr", intern.setdefault(key, len(intern)))
            if key in table:
                replace[v] = table[key]
                del edited.types[v]
                log.append((b, v, "reuse", table[key]))
                continue
            if merge and len(pred[b]) > 1 and all(key in available[p] for p in pred[b]):
                incoming = {p: available[p][key] for p in pred[b]}
                edited.phis[b][v] = incoming
                log.append((b, v, "phi", incoming))
            else:
                kept.append(inst)
                log.append((b, v, "compute", numbers[v]))
            table[key] = v
        available[b] = table
        edited.graph[b] = kept
    substitute(edited, replace)
    verify(fn, edited)
    return edited, log


def reads(fn, ir):
    """For a DAG, give the entire store one version. Reuse only dominating loads."""
    if has_cycle(ir.graph):
        raise ValueError("memory versions need an acyclic graph")
    _, pred, succ = cfg(ir.graph)
    _, parent, _ = dominance(ir.graph)
    edited = deepcopy(ir)
    versions, available, replace, log = {}, {}, {}, []
    degree = {b: len(pred[b]) for b in pred}
    queue = ["A"]
    for b in queue:
        incoming = {versions[p] for p in pred[b]}
        if not incoming:
            version = "entry"
        elif len(incoming) == 1:
            version = incoming.pop()
        else:
            version = ("join", b)
        table = {} if b == "A" else available[parent[b]].copy()
        kept = []
        for i, inst in enumerate(ir.graph[b]):
            # call records an integer. invoke can write through a view parameter.
            if inst[0] in {"store", "call", "invoke"}:
                version = ("effect", b, i)
            if inst[0] == "load":
                _, name, addr = inst
                key = (addr, ir.types[name], version)
                log.append((b, name, key, table.get(key)))
                if key in table:
                    replace[name] = table[key]
                    del edited.types[name]
                    continue
                table[key] = name
            kept.append(inst)
        edited.graph[b] = kept
        versions[b], available[b] = version, table
        for s in succ[b]:
            degree[s] -= 1
            if not degree[s]:
                queue.append(s)
    substitute(edited, replace)
    verify(fn, edited)
    return edited, log


def refine(fn, ir):
    """Optimistic congruence within a block, using simultaneous refinement."""
    shape, inputs = {}, {}
    for b, code in ir.graph.items():
        for name, incoming in ir.phis[b].items():
            order = tuple(sorted(incoming))
            shape[name] = (b, "phi", ir.types[name], order)
            inputs[name] = [incoming[p] for p in order]
        for inst in code:
            if inst[0] in OPS | {"set"}:
                name = inst[1]
                shape[name] = (b, inst[0], ir.types[name])
                inputs[name] = operands(inst)

    def classify(keys):
        ids = {}
        return {v: ids.setdefault(k, len(ids)) for v, k in keys.items()}

    history = [classify(shape)]
    while True:
        old = history[-1]

        def tag(x):
            if not isinstance(x, str):
                return literal(x)
            return ("class", old[x]) if x in old else ("name", x)

        keys = {}
        for v, data in shape.items():
            args = [tag(x) for x in inputs[v]]
            if data[1] in ("add", "mul"):
                args.sort()
            keys[v] = old[v], tuple(args)
        new = classify(keys)
        if new == old:
            break
        history.append(new)

    # shape fixes the defining block. First in order is available at all
    # later ordinary uses, and all phi uses occur on predecessor edges.
    first, replacements = {}, {}
    for name, color in history[-1].items():
        leader = first.setdefault(color, name)
        if leader != name:
            replacements[name] = leader
    edited = deepcopy(ir)
    substitute(edited, replacements)
    for name in replacements:
        del edited.types[name]
    for b, code in edited.graph.items():
        edited.phis[b] = {v: args for v, args in edited.phis[b].items()
                          if v not in replacements}
        edited.graph[b] = [op for op in code if definition(op) not in replacements]
    verify(fn, edited)
    return edited, history, replacements
