"""19–20. Select x86 patterns, schedule a block, and place simultaneous moves."""
from collections import Counter
from dataclasses import dataclass

from toycc.analysis.dataflow import definition, operands
from toycc.ir.ssa_ir import verify

CALLS = {"call", "invoke"}
# An operation in this set may interact with memory, fail, or perform an effect.
ORDERED = CALLS | {"add", "sub", "mul", "addr", "store", "load"}
ENDS = {"br", "jl", "jump", "ret"}


@dataclass
class Machine:
    params: tuple
    blocks: dict

    def layout(self):
        """Execution falls through the prologue into A. Preserve other blocks' order."""
        yield "A", self.blocks["A"]
        for name, code in self.blocks.items():
            if name != "A":
                yield name, code


def targets(inst):
    if inst[0] == "jump":
        return inst[1:]
    if inst[0] in ("br", "jl"):
        return inst[-2:]
    return ()


def writes(inst):
    if inst[0] == "parallel":
        return {d for d, s in inst[1:]}
    return set() if inst[0] in ENDS or inst[0] == "store" else {inst[1]}


def reads(inst):
    op = inst[0]
    if op == "parallel":
        args = (s for d, s in inst[1:])
    elif op == "jl":
        args = inst[1:3]
    else:
        args = operands(inst)
    return {x for x in args if isinstance(x, str)}


def schedule(code):
    """List scheduling in SSA. Keep the terminator last and ordered ops in order."""
    body = code[:-1]
    last, producer, pred = None, {}, []
    for i, inst in enumerate(body):
        deps = {producer[x] for x in reads(inst) if x in producer}
        if inst[0] in ORDERED:
            if last is not None:
                deps.add(last)
            last = i
        pred.append(deps)
        for v in writes(inst):
            producer[v] = i
    height = [1] * len(body)
    for i in reversed(range(len(body))):
        for p in pred[i]:
            height[p] = max(height[p], 1 + height[i])
    todo, result = set(range(len(body))), []
    while todo:
        ready = (i for i in todo if not pred[i] & todo)
        i = min(ready, key=lambda i: (-height[i], i))
        result.append(body[i])
        todo.remove(i)
    return result + code[-1:]


def select(fn, ir, *, reorder=True):
    verify(fn, ir)
    # A view only occurs as a parameter. Split its ABI components before liveness.
    def expand(args):
        for arg in args:
            yield arg
            if ir.types.get(arg) == "[i32]":
                yield arg + ".len"

    params = tuple(expand(fn.params))
    if len(params) > 6:
        raise ValueError("at most six integer-class arguments after view expansion")
    copies = {i[1]: i[2] for code in ir.graph.values() for i in code if i[0] == "set"}

    def root(x):
        while x in copies:
            x = copies[x]
        return x

    blocks, edges, count = {}, {}, Counter()
    for b, phis in ir.phis.items():
        for dest, incoming in phis.items():
            for p, x in incoming.items():
                edges.setdefault((p, b), []).append((dest, root(x)))
                count[root(x)] += 1
    for b, code in ir.graph.items():
        blocks[b] = []
        for inst in code:
            op = inst[0]
            if op == "set":
                continue
            args = tuple(map(root, operands(inst)))
            count.update(args)
            if op == "invoke":
                new = (*inst[:3], *expand(args))
            elif op == "addr":
                new = (*inst[:2], *expand(args))
            elif op == "br":
                new = ("br", *args, *targets(inst))
            elif op == "jump":
                new = inst
            elif op in ("ret", "store"):
                new = (op, *args)
            else:
                new = (op, definition(inst), *args)
            blocks[b].append(new)

    for b, code in blocks.items():
        # A private comparison feeding only a branch needs flags, not a boolean.
        if len(code) >= 2 and code[-2][0] == "lt" and code[-1][0] == "br":
            _, v, x, y = code[-2]
            if code[-1][1] == v and count[v] == 1:
                code[-2:] = [("jl", x, y, *targets(code[-1]))]
        if reorder:
            blocks[b] = schedule(code)
    place_edges(blocks, edges)
    return Machine(params, blocks)


def place_edges(blocks, edges):
    """Use original degrees. Redirect just the selected successor on a critical edge."""
    succ = {b: targets(code[-1]) for b, code in blocks.items()}
    incoming = Counter(s for choices in succ.values() for s in choices)
    for (p, b), pairs in edges.items():
        move = ("parallel", *pairs)
        if len(succ[p]) == 1:
            blocks[p].insert(-1, move)
        elif incoming[b] == 1:
            blocks[b].insert(0, move)
        else:
            new = f"E_{p}_{b}"
            term = blocks[p][-1]
            blocks[p][-1] = (*term[:-2], *(new if t == b else t for t in term[-2:]))
            blocks[new] = [move, ("jump", b)]


def serialize(pairs, temp):
    """Turn simultaneous assignments into moves. Each pair is (destination, source)."""
    todo = {}
    for d, s in pairs:
        if d in todo or temp in (d, s):
            raise ValueError("repeated destination or scratch in use")
        todo[d] = s
    todo = {d: s for d, s in todo.items() if d != s}
    while todo:
        sources = set(todo.values())
        free = next((d for d in todo if d not in sources), None)
        if free is not None:
            yield free, todo.pop(free)
        else:
            old = next(iter(todo))
            yield temp, old
            todo = {d: temp if s == old else s for d, s in todo.items()}
