"""Branch facts about one immutable i32 parameter, propagated on normal edges."""
from collections import deque
from copy import deepcopy
import sys

from common import HERE, HI, LO, prune, verify
sys.path.insert(0, str(HERE.parent / "abstract"))
from domains import join, meet


def split(bounds, test, name):
    if test and test[0] == "lt" and test[2] == name and type(test[3]) is int:
        k = test[3]
        return meet(bounds, (LO, k-1)), meet(bounds, (k, HI))
    return bounds, bounds


def infer(fn, ir, name):
    if fn.params.get(name) != "i32":
        raise ValueError("track an immutable i32 parameter")
    cmp = {op[1]: op for block in ir.graph.values() for op in block if op[0] == "lt"}
    at = dict.fromkeys(ir.graph)
    at["A"] = LO, HI
    queue = deque(["A"])
    edges = {}
    while queue:
        b = queue.popleft()
        end = ir.graph[b][-1]
        if end[0] == "br":
            targets = zip(end[2:], split(at[b], cmp.get(end[1]), name))
        elif end[0] == "jump":
            targets = [(end[1], at[b])]
        else:
            continue
        for t, answer in targets:
            edges[b, t] = answer
            new = join(at[t], answer)
            if new != at[t]:
                at[t] = new
                queue.append(t)
    return at, edges


def simplify(fn, ir, name):
    at, edges = infer(fn, ir, name)
    edited = deepcopy(ir)
    for b, code in edited.graph.items():
        term = code[-1]
        if at[b] is None or term[0] != "br":
            continue
        possible = [s for s in term[2:] if edges[b, s] is not None]
        if len(possible) == 1:
            code[-1] = ("jump", possible[0])
    # The first test that established the bound and its failure arm stay intact.
    prune(edited, fn.params)
    verify(fn, edited)
    return edited


def reuse_places(fn, ir):
    """Reuse a checked (view parameter, literal index) place, never a loaded value."""
    from common import dominance, substitute
    _, parent, _ = dominance(ir.graph)
    edited = deepcopy(ir)
    replacements = {}
    todo = [("A", {})]
    while todo:
        b, inherited = todo.pop()
        table = inherited.copy()
        kept = []
        for inst in ir.graph[b]:
            if (inst[0] == "addr" and fn.params.get(inst[2]) == "[i32]"
                    and type(inst[3]) is int):
                key = inst[2:]
                if key in table:
                    replacements[inst[1]] = table[key]
                    del edited.types[inst[1]]
                    continue
                table[key] = inst[1]
            kept.append(inst)
        edited.graph[b] = kept
        todo.extend((child, table) for child in ir.graph if parent[child] == b)
    substitute(edited, replacements)
    verify(fn, edited)
    return edited
