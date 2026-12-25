"""One unknown per block: OUT in forward analyses, IN in backward analyses."""
from collections import deque
from dataclasses import dataclass, field
from cfg import compute, dest, reads, uses, JUMPS


def join_sets(items):
    return frozenset().union(*items)


class Reaching:
    bottom = frozenset()
    backward = False
    join = staticmethod(join_sets)

    def __init__(self, g):
        self.initial = frozenset((v, "arg") for v in g.params)

    def transfer(self, p, code, incoming):
        current = set(incoming)
        for i, inst in enumerate(code):
            d = dest(inst)
            if d is not None:
                current = {(v, loc) for v, loc in current if v != d}
                current.add((d, f"{p}.{i}"))
        return frozenset(current)


class Live:
    bottom = initial = frozenset()
    backward = True
    join = staticmethod(join_sets)

    def transfer(self, p, code, outgoing):
        current = set(outgoing)
        for inst in reversed(code):
            current.discard(dest(inst))
            current.update(uses(inst))
        return frozenset(current)


UNKNOWN = "?"


class Constants:
    # None: no execution. A reachable point has a value or '?' for every name.
    # Only definitely assigned names can be used in the input graphs.
    bottom = None
    backward = False

    def __init__(self, g):
        self.initial = dict.fromkeys(g.types, UNKNOWN)

    def join(self, items):
        result = None
        for item in items:
            if item is None:
                continue
            if result is None:
                result = item.copy()
            else:
                for k, v in item.items():
                    if result[k] != v:
                        result[k] = UNKNOWN
        return result

    def transfer(self, p, code, incoming):
        if incoming is None:
            return None
        env = incoming.copy()
        for inst in code:
            if inst[0] in JUMPS:
                continue  # all CFG successors; no branch refinement here
            args = [env[v] if isinstance(v, str) else v for v in reads(inst)]
            try:
                value = UNKNOWN if UNKNOWN in args else compute(inst[0], *args)
            except OverflowError:
                value = UNKNOWN  # overapproximate normal successors; no safety proof
            env[inst[1]] = value
        return env


class System:
    def __init__(self, g, analysis):
        self.g, self.a = g, analysis
        self.order = g.order[::-1] if analysis.backward else g.order
        self.sources = g.succ if analysis.backward else g.pred
        self.users = g.pred if analysis.backward else g.succ

    def rhs(self, p, values):
        inputs = [values[q] for q in self.sources[p]]
        if not self.a.backward and p == self.g.entry:
            inputs.append(self.a.initial)
        # Live: a return has no successor. Empty union gives the exit boundary.
        return self.a.transfer(p, self.g.blocks[p], self.a.join(inputs))

    def audit(self, values):
        bad = {}
        for p in self.order:
            required = self.rhs(p, values)
            if required != values[p]:
                bad[p] = (values[p], required)
        return bad

    def start(self):
        return Run(dict.fromkeys(self.order, self.a.bottom))


@dataclass
class Run:
    values: dict
    changes: int = 0
    evaluations: int = 0
    enqueued: int = 0
    trace: list = field(default_factory=list)

    def update(self, p, value):
        self.evaluations += 1
        if value == self.values[p]:
            return False
        self.values[p] = value
        self.changes += 1
        return True


def rounds(system):
    """Synchronous iteration: read only the previous vector."""
    run = system.start()
    while True:
        prior = run.values.copy()
        for p in system.order:
            run.update(p, system.rhs(p, prior))
        if run.values == prior:
            return run


def worklist(system, *, omit=None, order=None):
    """omit is an intentional fault on a dependency (producer, user)."""
    run = system.start()
    queue = deque(system.order if order is None else order)
    pending = set(queue)
    if len(pending) != len(queue) or pending != set(system.order):
        raise ValueError("schedule must initially contain each equation once")
    run.enqueued = len(queue)
    while queue:
        p = queue.popleft()
        pending.remove(p)  # allow a self-dependency to re-enqueue p
        changed = run.update(p, system.rhs(p, run.values))
        if changed:
            for q in system.users[p]:
                if (p, q) != omit and q not in pending:
                    queue.append(q)
                    pending.add(q)
                    run.enqueued += 1
        run.trace.append((p, changed, run.values[p], tuple(queue)))
    return run


def path_outputs(g, a, target):
    """Enumerate *forward* syntactic prefixes on an acyclic input, through target."""
    if a.backward:
        raise ValueError("forward analyses only")
    todo = [(g.entry, (), a.initial)]
    while todo:
        p, prefix, incoming = todo.pop()
        if p in prefix:
            raise ValueError("use an acyclic graph for path enumeration")
        out = a.transfer(p, g.blocks[p], incoming)
        path = prefix + (p,)
        if p == target:
            yield path, out
        for q in reversed(g.succ[p]):
            todo.append((q, path, out))
