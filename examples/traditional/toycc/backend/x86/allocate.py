"""21. Two allocation algorithms, the same machine constraints and verifier."""
from dataclasses import dataclass
from toycc.backend.x86.machine import CALLS, reads, targets, writes

POOL = ("%r10", "%rbx", "%r12", "%r13", "%r14", "%r15")
PRESERVED = POOL[1:]


@dataclass
class Facts:
    points: list
    intervals: dict
    conflicts: dict
    across: set


def analyze(machine):
    blocks = machine.blocks
    entry = {b: set() for b in blocks}

    def exit_set(code):
        return set().union(*(entry[t] for t in targets(code[-1])))

    def before(inst, live):
        return (live - writes(inst)) | reads(inst)

    changed = True
    while changed:
        changed = False
        for b, code in reversed(list(blocks.items())):
            live = exit_set(code)
            for inst in reversed(code):
                live = before(inst, live)
            if entry[b] != live:
                entry[b] = live
                changed = True

    # One read point and one write point per instruction. Even dead destinations
    # write their location. All parameters are copied on entry, including dead ones.
    points = [("entry", set(machine.params))]
    across = set()
    for b, code in machine.layout():
        reverse, live = [], exit_set(code)
        for i in reversed(range(len(code))):
            inst = code[i]
            if inst[0] in CALLS:
                across |= live - writes(inst)
            reverse.append((f"{b}.{i}.out", live | writes(inst)))
            live = before(inst, live)
            reverse.append((f"{b}.{i}.in", live))
        points.extend(reversed(reverse))

    conflicts, intervals = {}, {}
    for i, (_, group) in enumerate(points):
        for v in sorted(group):
            conflicts.setdefault(v, set()).update(group - {v})
            lo = intervals[v][0] if v in intervals else i
            intervals[v] = (lo, i + 1)
    return Facts(points, intervals, conflicts, across)


def allowed(facts, v, pool):
    return [r for r in pool if v not in facts.across or r in PRESERVED]


def scan(facts, pool):
    """Whole-interval linear scan. Missing entries will get their own slots."""
    home, active = {}, set()
    end = lambda v: facts.intervals[v][1]
    for v in sorted(facts.intervals, key=lambda x: (facts.intervals[x][0], x)):
        start = facts.intervals[v][0]
        active = {u for u in active if end(u) > start}
        legal = allowed(facts, v, pool)
        free = [r for r in legal if all(home[u] != r for u in active)]
        if free:
            home[v] = free[0]
        else:
            choices = [u for u in active if home[u] in legal] + [v]
            victim = max(choices, key=lambda u: (end(u), u == v, u))
            if victim == v:
                continue
            home[v] = home.pop(victim)
            active.remove(victim)
        active.add(v)
    return home


def color(facts, pool):
    """Simplify using individual palette sizes. Optimistically try hard nodes too."""
    edges = facts.conflicts
    left, stack = set(edges), []
    while left:
        degree = {v: len(left & edges[v]) for v in left}
        easy = [v for v in left if degree[v] < len(allowed(facts, v, pool))]
        v = min(easy) if easy else max(left, key=lambda x: (degree[x], x))
        left.remove(v)
        stack.append(v)
    home = {}
    for v in reversed(stack):
        used = {home.get(u) for u in edges[v]}
        free = [r for r in allowed(facts, v, pool) if r not in used]
        if free:
            home[v] = free[0]
    return home


def verify_home(facts, home, pool):
    if home.keys() != facts.intervals.keys():
        raise ValueError("allocation incomplete")
    for v, r in home.items():
        if isinstance(r, int) and r >= 0:
            continue
        if r not in allowed(facts, v, pool):
            raise ValueError(f"illegal home {r} for {v}")
    for label, group in facts.points:
        seen = {}
        for v in sorted(group):
            r = home[v]
            if r in seen:
                raise ValueError(f"{label}: {v} aliases {seen[r]} in {r}")
            seen[r] = v


def allocate(machine, mode="scan", registers=2):
    if not 0 <= registers <= len(POOL):
        raise ValueError("register count outside the teaching pool")
    facts = analyze(machine)
    pool = POOL[:registers]
    if mode == "stack":
        home = {}
    elif mode == "scan":
        home = scan(facts, pool)
    elif mode == "color":
        home = color(facts, pool)
    else:
        raise ValueError(mode)
    for index, v in enumerate(sorted(facts.intervals.keys() - home.keys())):
        home[v] = index
    verify_home(facts, home, pool)
    return facts, home
