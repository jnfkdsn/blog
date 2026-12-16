"""Chapters 9–10. Facts on the normal edges of one reachable CFG."""
from collections import defaultdict, deque

from toycc.ir.lower import check


def definition(inst):
    return None if inst[0] in ("br", "jump", "ret", "store") else inst[1]


def operands(inst):
    """Variable/literal inputs only. Targets and function names are not inputs."""
    op = inst[0]
    if op == "jump":
        return ()
    if op == "br":
        return inst[1:2]
    if op in ("ret", "store"):
        return inst[1:]
    if op == "invoke":
        return inst[3:]
    return inst[2:]


def uses(inst):
    return {x for x in operands(inst) if isinstance(x, str)}


def cfg(graph):
    """A is a distinct entry. This IR identifies an edge by its two endpoints."""
    check(graph)
    reached, stack = set(), ["A"]
    succ = {}
    while stack:
        b = stack.pop()
        if b in reached:
            continue
        reached.add(b)
        end = graph[b][-1]
        targets = end[2:] if end[0] == "br" else end[1:] if end[0] == "jump" else ()
        if "A" in targets or len(set(targets)) != len(targets):
            raise ValueError("split backedges to entry or parallel edges first")
        succ[b] = targets
        stack.extend(targets)
    blocks = {b: graph[b] for b in graph if b in reached}
    pred = {b: [] for b in blocks}
    for b in blocks:
        for s in succ[b]:
            pred[s].append(b)
    return blocks, pred, succ


def solve(blocks, dependents, initial, update, *, reverse=False, trace=None):
    """One unknown per block. update(b, table) returns a new set."""
    facts = {b: set(initial) for b in blocks}
    queue = deque(reversed(blocks) if reverse else blocks)
    waiting = set(queue)
    while queue:
        b = queue.popleft()
        waiting.remove(b)  # a self-loop may enqueue b again
        old, new = facts[b], update(b, facts)
        if new != old:
            facts[b] = new
            for neighbor in dependents[b]:
                if neighbor not in waiting:
                    queue.append(neighbor)
                    waiting.add(neighbor)
        if trace is not None:
            trace.append((b, old, new, tuple(queue)))
    return facts


def reaching(graph, params=(), **options):
    blocks, pred, succ = cfg(graph)
    # A site is (variable, block, instruction number). Position 0 is a parameter.
    boundary = {(v, "A", 0) for v in params}
    sites = defaultdict(set)
    for d in boundary:
        sites[d[0]].add(d)
    gen, kill = {}, {}
    for b, code in blocks.items():
        last = {}
        for i, inst in enumerate(code, 1):
            v = definition(inst)
            if v is not None:
                last[v] = (v, b, i)
                sites[v].add(last[v])
        gen[b] = set(last.values())
    for b in blocks:
        kill[b] = set().union(*(sites[d[0]] for d in gen[b])) - gen[b]

    def incoming(b, out):
        return boundary if b == "A" else set().union(*(out[p] for p in pred[b]))

    out = solve(blocks, succ, set(), lambda b, table: gen[b] | (incoming(b, table) - kill[b]),
                **options)
    return {b: incoming(b, out) for b in blocks}, out


def liveness(graph, phis=None, **options):
    """Before phi definitions at entry. Each phi operand belongs to just one edge."""
    blocks, pred, succ = cfg(graph)
    phis = phis or {}
    use, defs, edge_use = {}, {}, defaultdict(set)
    for b, code in blocks.items():
        use[b], defs[b] = set(), set(phis.get(b, {}))
        for inputs in phis.get(b, {}).values():
            for p, arg in inputs.items():
                if isinstance(arg, str):
                    edge_use[p, b].add(arg)
        for inst in code:
            use[b] |= uses(inst) - defs[b]
            if (v := definition(inst)) is not None:
                defs[b].add(v)

    def live_out(b, table):
        return set().union(*(table[s] | edge_use[b, s] for s in succ[b]))

    inside = solve(blocks, pred, set(), lambda b, table: use[b] | (live_out(b, table) - defs[b]),
                   **options)
    edges = {(b, s): inside[s] | edge_use[b, s] for b in blocks for s in succ[b]}
    return inside, {b: live_out(b, inside) for b in blocks}, edges


def available(graph, **options):
    """Only scalar, side-effect-free expressions. This counts prior normal evaluations."""
    blocks, pred, succ = cfg(graph)
    def expression(inst):
        if inst[0] in ("add", "sub", "mul", "lt"):
            return (inst[0], *operands(inst))
        return None
    universe = {e for code in blocks.values() for inst in code if (e := expression(inst))}

    def incoming(b, out):
        return set() if b == "A" else set.intersection(*(out[p] for p in pred[b]))

    def transfer(b, out):
        facts = incoming(b, out)
        for inst in blocks[b]:
            if (e := expression(inst)):
                facts.add(e)
            # In x = x + 1 the expression with the new x is not available.
            if (v := definition(inst)) is not None:
                facts = {e for e in facts if v not in e[1:]}
        return facts

    out = solve(blocks, succ, universe, transfer, **options)
    return {b: incoming(b, out) for b in blocks}, out


def dominance(graph, **options):
    blocks, pred, succ = cfg(graph)

    def update(b, dom):
        if b == "A":
            return {"A"}
        return {b} | set.intersection(*(dom[p] for p in pred[b]))

    dom = solve(blocks, succ, set(blocks), update, **options)
    parent = {"A": None}
    for b in blocks:
        if b != "A":
            # The strict dominators form a chain. The nearest has the longest chain.
            parent[b] = max(dom[b] - {b}, key=lambda d: len(dom[d]))
    frontier = {b: set() for b in blocks}
    for join in blocks:
        if len(pred[join]) < 2:
            continue
        for p in pred[join]:
            runner = p
            while runner != parent[join]:
                frontier[runner].add(join)
                runner = parent[runner]
    return dom, parent, frontier
