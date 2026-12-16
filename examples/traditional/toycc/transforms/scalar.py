"""Chapter 14. In-place rewrites on verified scalar SSA. No speculative execution."""
from collections import Counter, deque

from toycc.analysis.dataflow import cfg, definition, operands, uses
from toycc.ir.ssa_ir import rename_instruction

PENDING, MANY = object(), object()


def join(x, y):
    if x is PENDING:
        return y
    if y is PENDING or (type(x) is type(y) and x == y):
        return x
    return MANY


def fold(op, args):
    if op not in ("set", "lt", "add", "sub", "mul") or MANY in args:
        return MANY
    if PENDING in args:
        return PENDING
    if op == "set":
        return args[0]
    x, y = args
    if op == "lt":
        return x < y
    z = x + y if op == "add" else x - y if op == "sub" else x * y
    return z if -(2**31) <= z < 2**31 else MANY


def analyze(ir, params, trace=None):
    """Dense fixed point over values and possibly executable normal edges."""
    facts = {v: MANY if v in params else PENDING for v in ir.types}
    reached, edges = {"A"}, set()

    def mark(b, s):
        reached.add(s)
        edges.add((b, s))

    def read(x):
        return facts.get(x, x)

    while True:
        old, count = facts.copy(), len(edges)
        deferred = []
        for b, code in ir.graph.items():
            if b not in reached:
                continue
            for v, incoming in ir.phis[b].items():
                for p, arg in incoming.items():
                    if (p, b) in edges:
                        facts[v] = join(facts[v], read(arg))
            for inst in code:
                v = definition(inst)
                if v is not None:
                    result = fold(inst[0], [read(x) for x in operands(inst)])
                    facts[v] = join(facts[v], result)
            end = code[-1]
            if end[0] == "jump":
                mark(b, end[1])
            if end[0] == "br":
                _, cond, yes, no = end
                test = read(cond)
                if test is PENDING:
                    deferred.extend([(b, yes), (b, no)])
                if test is True or test is MANY:
                    mark(b, yes)
                if test is False or test is MANY:
                    mark(b, no)
        if trace is not None:
            trace.append((facts.copy(), edges.copy()))
        if facts != old or count != len(edges):
            continue
        # Never prune an edge merely because we are waiting on its condition.
        missing = set(deferred) - edges
        if not missing:
            return facts, edges
        for b, s in missing:
            mark(b, s)


def substitute(ir, replacements):
    """Resolve a chain once per use. Names of blocks, functions and definitions stay put."""
    def resolve(x):
        while x in replacements:
            x = replacements[x]
        return x

    for b, code in ir.graph.items():
        for args in ir.phis[b].values():
            for p, x in args.items():
                args[p] = resolve(x)
        code[:] = [rename_instruction(i, resolve, lambda v: v) for i in code]


def constants(ir, params):
    facts, _ = analyze(ir, params)
    known = {v: x for v, x in facts.items() if type(x) in (bool, int)}
    substitute(ir, known)
    for code in ir.graph.values():
        for i, inst in enumerate(code):
            if definition(inst) in known:  # fold() never returns a constant for effects
                code[i] = ("set", inst[1], known[inst[1]])


def prune(ir, params):
    for code in ir.graph.values():
        end = code[-1]
        if end[0] == "br" and type(end[1]) is bool:
            code[-1] = ("jump", end[2] if end[1] else end[3])
    ir.graph, pred, _ = cfg(ir.graph)
    for b in list(ir.phis):
        if b not in ir.graph:
            del ir.phis[b]
            continue
        for v, args in ir.phis[b].items():
            ir.phis[b][v] = {p: args[p] for p in pred[b]}
    # Deleting one trivial phi can expose another. Ignore a phi's own backedge.
    while True:
        changed = False
        for phis in ir.phis.values():
            for v in list(phis):
                inputs = {x for x in phis[v].values() if x != v}
                if len(inputs) == 1:
                    del phis[v]
                    substitute(ir, {v: inputs.pop()})
                    changed = True
        if not changed:
            break
    live = {v for phis in ir.phis.values() for v in phis}
    live.update(v for code in ir.graph.values() for i in code if (v := definition(i)) is not None)
    # Parameters have no defining instruction. Drop only definitions we actually lost.
    for v in list(ir.types):
        if v not in live and v not in params:
            del ir.types[v]


def cse(ir, parent):
    """A fresh expression table for each dominator-tree path, including within a block."""
    children = {b: [] for b in ir.graph}
    for b in ir.graph:
        if b != "A":
            children[parent[b]].append(b)
    replace = {}
    stack = [("A", {})]
    while stack:
        b, inherited = stack.pop()
        table, kept = inherited.copy(), []
        for inst in ir.graph[b]:
            inst = rename_instruction(inst, lambda v: replace.get(v, v), lambda v: v)
            if inst[0] in ("add", "sub", "mul", "lt", "addr"):
                key = (inst[0], *operands(inst))  # fixed operand types & checked arithmetic
                if key in table:
                    replace[inst[1]] = table[key]
                    del ir.types[inst[1]]
                    continue
                table[key] = inst[1]
            kept.append(inst)
        ir.graph[b] = kept
        stack.extend((s, table) for s in children[b])
    substitute(ir, replace)


def total(inst):
    """Pure and guaranteed to finish for every well-typed input at this point."""
    op = inst[0]
    if op in ("set", "lt", "load"):  # addr already checked the view
        return True
    if op not in ("add", "sub", "mul"):
        return False
    a, b = operands(inst)
    if type(a) is type(b) is int:
        return fold(op, [a, b]) is not MANY
    return (op == "add" and 0 in (a, b) or op == "sub" and b == 0
            or op == "mul" and (0 in (a, b) or 1 in (a, b)))


def dce(ir):
    """Count distinct users. A phi with two equal inputs counts as one user."""
    counts, removable = Counter(), {}
    for b, code in ir.graph.items():
        for v, args in ir.phis[b].items():
            refs = {x for x in args.values() if isinstance(x, str)}
            counts.update(refs)
            removable[v] = refs
        for inst in code:
            counts.update(uses(inst))
            if total(inst):
                removable[definition(inst)] = uses(inst)
    dead = {v for v in removable if counts[v] == 0}
    work = deque(sorted(dead))
    while work:
        v = work.popleft()
        del ir.types[v]
        for x in removable[v]:
            counts[x] -= 1
            if counts[x] == 0 and x in removable:
                dead.add(x)
                work.append(x)
    for b, code in ir.graph.items():
        ir.phis[b] = {v: args for v, args in ir.phis[b].items() if v not in dead}
        code[:] = [inst for inst in code if definition(inst) not in dead]
