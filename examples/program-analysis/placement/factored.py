"""SSA PRE for the single mutable operand of x+1, on the same normalized
graph as lazy.py. Compare Kennedy et al. (TOPLAS 1999, Sec. 3). We use the
operand's assignments as kills and let toycc construct the final scalar SSA.
"""
from collections import defaultdict, deque
from support import dominance
from sites import Plan


def candidates(g, frontier):
    """Include operand merges as well as the IDF of the real occurrences."""
    work, placed = list(g.use | g.kill), set()
    while work:
        for j in frontier[work.pop()]:
            if j not in placed:
                placed.add(j)
                work.append(j)
    return placed


def rename(g, phi, parent):
    """For each operand record the nearest expression Phi (or None)
    and the last real occurrence after it (or None). Kills forget both.
    """
    incoming = {j: {} for j in phi}
    unsafe = set()
    children = defaultdict(list)
    for b, p in parent.items():
        children[p].append(b)
    work = [("A", None, None)]
    while work:
        b, source, real = work.pop()
        if b in phi:
            source, real = b, None
        if b in g.use:
            real = b
        if b in g.kill or not g.succ[b]:
            if source is not None and real is None:
                unsafe.add(source)
            source, real = None, None
        for s in g.succ[b]:
            if s in phi:
                incoming[s][b] = (source, real)
        work.extend((child, source, real) for child in children[b])
    return incoming, unsafe


def decisions(incoming, unsafe):
    """Each propagation visits expression dependencies, not all CFG sites."""
    phi = set(incoming)
    users = defaultdict(set)
    upward = defaultdict(set)
    missing, used = set(), set()
    for f, operands in incoming.items():
        for parent, real in operands.values():
            if real is not None:
                used.add(f)
            elif parent is None:
                missing.add(f)
            else:
                users[parent].add(f)
                upward[f].add(parent)

    def closure(seeds, edges, allowed):
        found = set(seeds) & allowed
        work = deque(found)
        while work:
            for f in edges[work.popleft()] & allowed:
                if f not in found:
                    found.add(f)
                    work.append(f)
        return found

    # An intervening real occurrence protects a source from these resets.
    down = phi - closure(unsafe, upward, phi)
    can = phi - closure(missing, users, phi - down)
    # A real occurrence already seeds its user, so only empty links need traversal.
    will = closure(used, users, can)
    later = can - will
    insert = {p for f in will for p, (source, real) in incoming[f].items()
              if real is None and source not in will}
    return dict(down=down, can=can, later=later, will=will, insert=insert)


def finalize(g, parent, phi, will, insert):
    """Name the sources of all reloads. Only save results that are consumed.
    A phi needs its incoming definitions only when a reload needs the phi.
    """
    children = defaultdict(list)
    for b, p in parent.items():
        children[p].append(b)
    sources = {j: {} for j in will}
    reloads = {}
    work = [("A", None)]
    while work:
        b, value = work.pop()
        if b in phi:
            # Even a rejected merge ends the old name. A dominating real
            # occurrence before a branch may have been killed on either arm.
            value = ("phi", b) if b in will else None
        if b in insert:
            value = ("new", b)
        if b in g.use:
            if value is None:
                value = ("real", b)
            else:
                reloads[b] = value
        if b in g.kill:
            value = None
        for s in g.succ[b]:
            if s in will:
                sources[s][b] = value
        work.extend((c, value) for c in children[b])

    todo, seen, save = list(reloads.values()), set(), set()
    while todo:
        origin = todo.pop()
        if origin is None:
            raise ValueError("missing incoming value")
        if origin in seen:
            continue
        seen.add(origin)
        kind, b = origin
        if kind == "phi":
            todo.extend(sources[b].values())
        else:
            save.add(b)
    return Plan(save, set(reloads) | (save & g.use)), reloads


def solve(g):
    _, parent, frontier = dominance(g.code)
    phi = candidates(g, frontier)
    incoming, unsafe = rename(g, phi, parent)
    facts = decisions(incoming, unsafe)
    plan, reloads = finalize(g, parent, phi, facts["will"], facts["insert"])
    return plan, facts, incoming, reloads
