"""One operation per reachable node. All addresses are stable across visits."""
from collections import deque
from dataclasses import dataclass

from bridge import cfg, dominance
from regions import Span, disjoint, exact, offsets, killed, stable


@dataclass(frozen=True)
class Op:
    kind: str
    reads: object = ()   # alternatives, () for none, None for unknown
    writes: object = ()
    value: int = 0       # little-endian, unsigned, fits every store alternative

    def __post_init__(self):
        reads, writes = stable(self.reads, self.writes)
        object.__setattr__(self, "reads", reads)
        object.__setattr__(self, "writes", writes)


def store(s, n):
    return Op("store", (), (s,), n)


def read(s):
    return Op("read", (s,))


class Flow:
    def __init__(self, ops, succ):
        self.ops = ops
        graph = {}
        for b, op in ops.items():
            arcs = tuple(succ.get(b, ()))
            if len(arcs) > 2 or (not arcs) != (op.kind in {"ret", "fail"}):
                raise ValueError("use explicit exits and at most two successors")
            graph[b] = [("br", "cond", *arcs) if len(arcs) == 2 else
                        ("jump", *arcs) if arcs else ("ret", 0)]
        blocks, self.pred, self.succ = cfg(graph)
        if set(blocks) != set(ops):
            raise ValueError("unreachable block")
        self.dom, parent, frontier = dominance(graph)
        children = {b: [] for b in blocks}
        for b, p in parent.items():
            if p is not None:
                children[p].append(b)
        # Unpruned iterated dominance frontier for one abstract memory variable.
        todo = [b for b, op in ops.items() if op.writes != ()]
        self.phi = {}
        while todo:
            for j in frontier[todo.pop()]:
                if j not in self.phi:
                    self.phi[j] = {}
                    todo.append(j)

        self.before = {}
        work = [("A", "entry")]
        while work:
            b, old = work.pop()
            incoming = "p:"+b if b in self.phi else old
            self.before[b] = incoming
            current = "d:"+b if ops[b].writes != () else incoming
            for j in self.succ[b]:
                if j in self.phi:
                    self.phi[j][b] = current
            work.extend((child, current) for child in children[b])

    def clobbers(self, b, area, trace=None):
        """First possible modifiers before b. A phi can have several answers."""
        area, = stable(area)
        blockers, seen = set(), set()
        todo = [self.before[b]]
        while todo:
            v = todo.pop()
            if v in seen:
                continue
            seen.add(v)
            if trace is not None:
                trace.append(v)
            if v == "entry":
                blockers.add(v)
            elif v.startswith("p:"):
                todo.extend(self.phi[v[2:]].values())
            elif disjoint(area, self.ops[v[2:]].writes):
                todo.append(self.before[v[2:]])
            else:
                blockers.add(v)
        return blockers

    def dense(self, b, area):
        """Independent check by walking the original CFG backwards."""
        area, = stable(area)
        todo = list(self.pred[b])
        blockers = set() if todo else {"entry"}
        seen = set()
        while todo:
            p = todo.pop()
            if p in seen:
                continue
            seen.add(p)
            if not disjoint(area, self.ops[p].writes):
                blockers.add("d:"+p)
            elif not self.pred[p]:
                blockers.add("entry")
            else:
                todo.extend(self.pred[p])
        return blockers

    def forward(self, b):
        op = self.ops[b]
        if op.kind != "read":
            raise ValueError("need an ordinary read")
        values = set()
        for v in self.clobbers(b, op.reads):
            if v == "entry":
                return None
            source = self.ops[v[2:]]
            if source.kind != "store" or not exact(source.writes, op.reads):
                return None
            values.add(source.value)
        return values.pop() if len(values) == 1 else None

    def reuse(self, first, second):
        a, b = self.ops[first], self.ops[second]
        if (first == second or first not in self.dom[second] or
                a.kind != "read" or b.kind != "read" or not exact(a.reads, b.reads)):
            return False
        # Stop at the last *dynamic* execution of first on each incoming path.
        todo, seen = list(self.pred[second]), {first}
        while todo:
            p = todo.pop()
            if p not in seen:
                if not disjoint(self.ops[p].writes, a.reads):
                    return False
                seen.add(p)
                todo.extend(self.pred[p])
        return True

    def observer(self, b):
        """Return one possible observer and surviving byte, or None if dead.
        External callers see the entire store even on failure.
        """
        op = self.ops[b]
        if op.kind != "store" or not exact(op.writes, op.writes):
            raise ValueError("need one fixed total store")
        area, = op.writes
        todo = deque((p, i) for p in self.succ[b] for i in range(area.width))
        seen = set()
        while todo:
            p, i = todo.popleft()
            if (p, i) in seen:
                continue
            seen.add((p, i))
            use = self.ops[p]
            if use.kind in {"ret", "fail"} or i in offsets(area, use.reads):
                return p, i
            if use.kind == "store" and i in killed(area, use.writes):
                continue
            todo.extend((q, i) for q in self.succ[p])
        return None

    def execute(self, decisions=(), *, skip=None, replace=None):
        """Run the deterministic byte fragment. Log each read result and final bytes.
        A replacement is an integer constant or an earlier read's register name.
        """
        it = iter(decisions)
        mem, regs, log = {}, {}, []
        p = "A"
        while True:
            op = self.ops[p]
            if op.kind in {"ret", "fail"}:
                return op.kind, log, mem
            if op.kind == "store" and skip != p:
                s, = op.writes
                for i, byte in enumerate(op.value.to_bytes(s.width, "little")):
                    mem[s.obj, s.start+i] = byte
            elif op.kind == "read":
                s, = op.reads
                if replace and p in replace:
                    v = replace[p]
                    n = regs[v] if isinstance(v, str) else v
                else:
                    n = int.from_bytes(bytes(mem.get((s.obj, s.start+i), 0)
                                             for i in range(s.width)), "little")
                regs[p] = n
                log.append((p, n))
            elif op.kind not in {"store", "branch"}:
                raise ValueError("calls are analysis inputs only")
            arcs = self.succ[p]
            p = arcs[0] if len(arcs) == 1 else arcs[next(it)]


X = Span("a", 0, 4)
Y = Span("b", 0, 4)


def diamond(effect):
    return Flow({"A": store(X, 7), "C": Op("branch"), "W": effect,
                 "J": read(X), "Z": Op("ret")},
                {"A": "C", "C": "JW", "W": "J", "J": "Z"})


def repeat(effect):
    return Flow({"A": store(X, 7), "H": Op("branch"), "B": read(X),
                 "W": effect, "Z": Op("ret")},
                {"A": "H", "H": "ZB", "B": "W", "W": "H"})


def overwrite(upper=True, fail=False):
    low = store(Span("a", 0, 2), 0x1111)
    high = store(Span("a", 2, 2), 0x2222)
    return Flow({"A": store(X, 0x44332211), "C": Op("branch"),
                 "L": low, "U": high if upper else Op("branch"),
                 "F": Op("fail") if fail else store(X, 0), "Z": Op("ret")},
                {"A": "C", "C": "LF", "L": "U", "U": "Z",
                 "F": "" if fail else "Z"})
