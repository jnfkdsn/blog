"""Flow-insensitive inclusion constraints. Node identity and target identity differ."""
from collections import Counter, deque
from cells import names


def scan(code):
    code = tuple(code)
    sets = {n: set() for n in names(code)}
    counts = Counter()
    while True:
        changed = False
        counts["passes"] += 1
        for op, x, y in code:
            counts["statements"] += 1
            if op in {"&", "new"}:
                pairs = [(x, {y})]
            elif op == "=":
                pairs = [(x, sets[y])]
            elif op == "read":
                pairs = [(x, sets[o]) for o in sets[y]]
            else:
                pairs = [(o, sets[y]) for o in sets[x]]
            for dest, src in pairs:
                before = len(sets[dest])
                sets[dest].update(src)
                added = len(sets[dest]) - before
                counts["facts"] += added
                changed |= bool(added)
        if not changed:
            return sets, counts


def components(nodes, edges):
    """Iterative Kosaraju, over unconditional copy edges only."""
    nodes, edges = tuple(nodes), tuple(edges)
    out = {x: [] for x in nodes}
    rev = {x: [] for x in nodes}
    for u, v in edges:
        out[u].append(v)
        rev[v].append(u)
    seen, order = set(), []
    for seed in nodes:
        work = [(seed, False)]
        while work:
            v, done = work.pop()
            if done:
                order.append(v)
            elif v not in seen:
                seen.add(v)
                work.append((v, True))
                work.extend((n, False) for n in out[v])
    rep = {}
    for seed in reversed(order):
        work = [seed]
        while work:
            v = work.pop()
            if v not in rep:
                rep[v] = seed
                work.extend(rev[v])
    return rep


def solve(code, *, collapse=False, replay=True, trace=None):
    """One event per new pair. replay=False is an intentional unsound control."""
    code = tuple(code)
    nodes = names(code)
    copies = [(y, x) for op, x, y in code if op == "="]
    rep = components(nodes, copies) if collapse else {x: x for x in nodes}
    reps = set(rep.values())
    data = {r: set() for r in reps}
    # Dicts serve as ordered sets.
    out, reads, writes = ({r: {} for r in reps} for _ in range(3))
    counts = Counter()
    queue = deque()
    history = {r: [] for r in reps}

    def add(x, o):
        # Only x is canonicalized. o denotes a location, not a solution row.
        if o not in data[x]:
            data[x].add(o)
            history[x].append(o)
            queue.append((x, o))
            counts["facts"] += 1
            if trace is not None:
                trace.append(f"fact {x} -> &{o}")

    def edge(u, v):
        if v == u or v in out[u]:
            return
        out[u][v] = True
        counts["edges"] += 1
        if trace is not None:
            trace.append(f"edge {u} -> {v} old={history[u]}")
        if replay:
            for o in history[u]:
                counts["replay"] += 1
                add(v, o)

    for op, x, y in code:
        if op == "read":
            reads[rep[y]][rep[x]] = True
        elif op == "write":
            writes[rep[x]][rep[y]] = True
    for u, v in copies:
        edge(rep[u], rep[v])
    for op, x, y in code:
        if op in {"&", "new"}:
            add(rep[x], y)
    while queue:
        x, o = queue.popleft()
        for dest in out[x]:
            counts["send"] += 1
            add(dest, o)
        for dest in reads[x]:
            counts["indirect"] += 1
            edge(rep[o], dest)
        for src in writes[x]:
            counts["indirect"] += 1
            edge(src, rep[o])
    return {n: data[rep[n]].copy() for n in nodes}, counts
