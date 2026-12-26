"""Backward marking with explicit edge decisions. Redirect only proven quiet regions."""
from collections import deque
from copy import deepcopy

from common import cfg, definition, prune, uses, verify
from toycc.transforms.scalar import total


def postdom(graph):
    blocks, _, succ = cfg(graph)
    # None is a virtual normal exit. Diagnose exitless regions separately.
    nxt = {b: succ[b] or (None,) for b in blocks}
    can_exit = {None}
    while True:
        more = {b for b in blocks if can_exit.intersection(nxt[b])} - can_exit
        if not more:
            break
        can_exit.update(more)
    if set(blocks) - can_exit:
        raise ValueError("a block has no finite path to a return")
    pd = {b: set(can_exit) for b in blocks}
    pd[None] = {None}
    while True:
        updated = {None: {None}}
        for b, children in nxt.items():
            updated[b] = {b} | set.intersection(*(pd[s] for s in children))
        if updated == pd:
            break
        pd = updated
    parent = {b: max(pd[b] - {b}, key=lambda t: len(pd[t])) for b in blocks}
    controlled_by = {b: set() for b in blocks}
    for b in blocks:
        for s in succ[b]:
            # Strict postdominance excludes b itself. Keep possible self-dependence.
            for target in pd[s] - (pd[b] - {b}):
                controlled_by[target].add((b, s))
    return pd, parent, controlled_by


def has_cycle(graph):
    blocks, pred, succ = cfg(graph)
    incoming = {b: len(pred[b]) for b in blocks}
    ready = [b for b in blocks if not incoming[b]]
    removed = 0
    while ready:
        b = ready.pop()
        removed += 1
        for s in succ[b]:
            incoming[s] -= 1
            if incoming[s] == 0:
                ready.append(s)
    return removed != len(blocks)


def terminator(ir, b):
    return b, len(ir.graph[b]) - 1


def mark(ir, keep=()):
    cyclic = has_cycle(ir.graph)
    if cyclic:
        parent, deps = {}, {b: set() for b in ir.graph}
    else:
        _, parent, deps = postdom(ir.graph)
    defs, live, work = {}, set(), deque()

    def require(key):
        if key not in live:
            live.add(key)
            work.append(key)

    for b, code in ir.graph.items():
        for name in ir.phis[b]:
            defs[name] = (b, name)
        for i, op in enumerate(code):
            v = definition(op)
            if v is not None:
                defs[v] = (b, i)
            if op[0] in ("jump", "br"):
                if cyclic or b in keep:
                    require((b, i))
            elif not total(op):
                require((b, i))

    while work:
        b, pos = work.popleft()
        for controller, _ in deps[b]:
            require(terminator(ir, controller))
        if isinstance(pos, str):
            incoming = ir.phis[b][pos]
            for p in incoming:
                require(terminator(ir, p))
            inputs = incoming.values()
        else:
            inputs = uses(ir.graph[b][pos])
        for v in inputs:
            if v in defs:
                require(defs[v])
    return live, parent


def quiet_region(ir, live, start, stop):
    """Every path to stop must be free of marked events, definitions and decisions."""
    if stop is None or any((stop, v) in live for v in ir.phis[stop]):
        return False
    marked_blocks = {b for b, _ in live}
    stack = list(ir.graph[start][-1][2:])
    seen = set()
    while stack:
        b = stack.pop()
        if b == stop or b in seen:
            continue
        if b in marked_blocks:
            return False
        seen.add(b)
        term = ir.graph[b][-1]
        if term[0] == "ret":
            return False
        stack.extend(term[1:] if term[0] == "jump" else term[2:])
    return True


def simplify(fn, ir):
    # If an unmarked branch cannot be redirected, its condition and its
    # controllers have to participate in marking. Stop only at a closed set.
    keep = set()
    while True:
        live, parent = mark(ir, keep)
        redirects, extra = {}, set()
        for b, code in ir.graph.items():
            if code[-1][0] == "br" and terminator(ir, b) not in live:
                if quiet_region(ir, live, b, parent[b]):
                    redirects[b] = parent[b]
                else:
                    extra.add(b)
        if not extra:
            break
        keep |= extra

    edited = deepcopy(ir)
    for b, code in edited.graph.items():
        edited.phis[b] = {v: xs for v, xs in ir.phis[b].items() if (b, v) in live}
        term = ("jump", redirects[b]) if b in redirects else code[-1]
        edited.graph[b] = [op for i, op in enumerate(code[:-1]) if (b, i) in live] + [term]
    prune(edited, fn.params)
    verify(fn, edited)
    return edited, redirects
