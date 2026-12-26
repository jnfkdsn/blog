"""Dense environments, SSA equations and conditional edge activation."""
from collections import defaultdict, deque
from copy import deepcopy
from dataclasses import dataclass, replace

from common import cfg, definition, operands, prune, substitute, uses, verify
from toycc.transforms.scalar import PENDING, MANY, analyze, fold, join


def fmt(x):
    return "pending" if x is PENDING else "many" if x is MANY else str(x)


def environments(ir, params):
    """All CFG edges. Transfer every block with a full environment at its exit."""
    blocks, pred, _ = cfg(ir.graph)
    keys = list(ir.types)
    out = {b: dict.fromkeys(keys, PENDING) for b in blocks}

    def operand(env, x):
        return env[x] if isinstance(x, str) else x

    while True:
        changed = False
        for b, code in blocks.items():
            env = dict.fromkeys(keys, PENDING)
            if b == "A":
                env.update(dict.fromkeys(params, MANY))
            for p in pred[b]:
                for v in keys:
                    env[v] = join(env[v], out[p][v])
            # A phi reads the corresponding predecessor, not the joined env.
            for v, incoming in ir.phis[b].items():
                item = PENDING
                for p, x in incoming.items():
                    item = join(item, operand(out[p], x))
                env[v] = item
            for op in code:
                dest = definition(op)
                if dest is not None:
                    env[dest] = fold(op[0], [operand(env, x) for x in operands(op)])
            if env != out[b]:
                out[b] = env
                changed = True
        if not changed:
            return out


def reference(ir, params):
    """Count visits to definitions in the unmodified toycc full sweep."""
    visits = 0
    trace = []

    class Observed(list):
        def __init__(self, block, code):
            super().__init__(code)
            self.count = len(ir.phis[block]) + sum(definition(i) is not None for i in code)

        def __iter__(self):
            nonlocal visits
            visits += self.count
            return super().__iter__()

    watched = replace(ir, graph={b: Observed(b, ops) for b, ops in ir.graph.items()})
    values, edges = analyze(watched, params, trace)
    return values, edges, visits, len(trace)


@dataclass
class Answer:
    values: dict
    edges: set
    visits: int
    log: list


def solve(ir, params, *, conditional=True, stack=False, omit=None):
    """omit='edge' or 'value' disables ONE class of phi notifications for study."""
    values = {k: MANY if k in params else PENDING for k in ir.types}
    users, tasks, local = defaultdict(list), {}, defaultdict(list)
    for b, code in ir.graph.items():
        for v, incoming in ir.phis[b].items():
            key = (b, v)
            tasks[key] = ("phi", v, incoming)
            local[b].append(key)
            for arg in incoming.values():
                if isinstance(arg, str):
                    users[arg].append(key)
        for index, op in enumerate(code):
            if op[0] in ("ret", "store"):
                continue
            key = (b, index)
            tasks[key] = op
            local[b].append(key)
            for arg in sorted(uses(op)):
                users[arg].append(key)

    queue, waiting = deque(), set()
    active, edges, log = {"A"}, set(), []
    visits = 0

    def schedule(key):
        if key[0] in active and key not in waiting:
            queue.append(key)
            waiting.add(key)

    def reach(src, dst):
        if (src, dst) in edges:
            return
        log.append(f"edge {src}->{dst}")
        edges.add((src, dst))
        if dst not in active:
            active.add(dst)
            for task in local[dst]:
                schedule(task)
        elif omit != "edge":
            for phi in ir.phis[dst]:
                schedule((dst, phi))

    def read(x):
        return values[x] if isinstance(x, str) else x

    for key in local["A"]:
        schedule(key)
    while True:
        while queue:
            key = queue.pop() if stack else queue.popleft()
            waiting.remove(key)
            b, _ = key
            op = tasks[key]
            if op[0] == "jump":
                reach(b, op[1])
                continue
            if op[0] == "br":
                c = read(op[1])
                if not conditional or c is True or c is MANY:
                    reach(b, op[2])
                if not conditional or c is False or c is MANY:
                    reach(b, op[3])
                continue
            visits += 1
            v = definition(op)
            if op[0] == "phi":
                candidate = PENDING
                for pred, arg in op[2].items():
                    if (pred, b) in edges:
                        candidate = join(candidate, read(arg))
            else:
                candidate = fold(op[0], [read(x) for x in operands(op)])
            old = values[v]
            values[v] = join(old, candidate)
            log.append(f"{b} {v} {fmt(old)} -> {fmt(values[v])}")
            if values[v] != old:
                for user in users[v]:
                    if omit == "value" and tasks[user][0] == "phi":
                        continue
                    schedule(user)

        # Match toycc's conservative completion only after quiescence.
        missing = set()
        for b in active:
            term = ir.graph[b][-1]
            if term[0] == "br" and read(term[1]) is PENDING:
                missing.update((b, dst) for dst in term[2:])
        missing -= edges
        if not missing:
            return Answer(values, edges, visits, log)
        log.append("complete pending branches")
        for edge in sorted(missing):
            reach(*edge)


def simplify(fn, ir):
    answer = solve(ir, fn.params)
    edited = deepcopy(ir)
    replacements = {v: c for v, c in answer.values.items() if type(c) in (int, bool)}
    substitute(edited, replacements)
    for code in edited.graph.values():
        for i, op in enumerate(code):
            v = definition(op)
            if v in replacements:
                code[i] = ("set", v, replacements[v])
    prune(edited, fn.params)
    verify(fn, edited)
    return edited
