"""Instruction-level semantics for the scalar subset of workshop/BRIDGE.md."""
from collections import deque
import json
from pathlib import Path

LIMIT = 2**31
OPS = {"set": 2, "add": 3, "sub": 3, "mul": 3, "lt": 3,
       "jump": 1, "br": 3, "ret": 1}
JUMPS = {"jump", "br", "ret"}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def literal(v):
    if type(v) is bool:
        return "bool"
    if type(v) is int and -LIMIT <= v < LIMIT:
        return "i32"
    raise ValueError(f"not a bool or i32: {v!r}")


def reads(inst):
    op, *args = inst
    if op in JUMPS:
        return [] if op == "jump" else args[:1]
    return args[1:]


def uses(inst):
    return {v for v in reads(inst) if isinstance(v, str)}


def dest(inst):
    return None if inst[0] in JUMPS else inst[1]


def successors(last):
    op, *args = last
    if op == "ret":
        return []
    return args if op == "jump" else args[1:]


def load(name):
    path = Path(__file__).with_name("graphs") / (name + ".json")
    return Graph(json.loads(path.read_text(encoding="utf-8")))


class Graph:
    def __init__(self, obj):
        self.entry, self.blocks = obj["entry"], obj["blocks"]
        self.params = dict(obj["params"])
        check(len(self.params) == len(obj["params"]), "duplicate parameter")
        check(all(t in ("i32", "bool") for t in self.params.values()), "types")
        check(self.entry in self.blocks, "missing entry")
        self.succ = {}
        for p, code in self.blocks.items():
            check(isinstance(p, str) and p and code, "name or empty block")
            for i, inst in enumerate(code):
                op = inst[0]
                check(op in OPS and len(inst) == OPS[op]+1, f"{p}.{i}: operation")
                check((op in JUMPS) == (i == len(code)-1), f"{p}.{i}: terminator")
                if op not in JUMPS:
                    check(isinstance(inst[1], str) and inst[1], "destination")
            targets = successors(code[-1])
            check(len(set(targets)) == len(targets), "duplicate edge")
            check(all(q in self.blocks and q != self.entry for q in targets), "target")
            self.succ[p] = targets
        seen, todo = set(), [self.entry]
        while todo:
            p = todo.pop()
            if p not in seen:
                seen.add(p)
                todo.extend(self.succ[p])
        self.order = [p for p in self.blocks if p in seen]
        self.dead = set(self.blocks) - seen
        self.pred = {p: [] for p in self.order}
        for p in self.order:
            for q in self.succ[p]:
                self.pred[q].append(p)
        self._check_reachable()

    def _check_reachable(self):
        # A structural path lacking an assignment is a bad input, even
        # if that path turns out to be infeasible. Intersect incoming names.
        self.types = dict(self.params)
        check(all(isinstance(v, str) and v for v in self.params), "parameter")
        before = {self.entry: set(self.params)}
        todo = deque([self.entry])
        while todo:
            p = todo.popleft()
            defined = before[p].copy()
            for i, ins in enumerate(self.blocks[p]):
                loc = f"{p}.{i}"
                check(uses(ins) <= defined, loc+": undefined read")
                ts = [self.types[v] if isinstance(v, str) else literal(v)
                      for v in reads(ins)]
                op = ins[0]
                if op == "set":
                    result = ts[0]
                elif op in JUMPS:
                    expected = {"jump": [], "br": ["bool"], "ret": ["i32"]}
                    check(ts == expected[op], loc+": operand types")
                    continue
                else:
                    check(ts == ["i32", "i32"], loc+": operand types")
                    result = "bool" if op == "lt" else "i32"
                d = dest(ins)
                check(self.types.setdefault(d, result) == result, loc+": changed type")
                defined.add(d)
            for q in self.succ[p]:
                if q not in before or not before[q] <= defined:
                    before[q] = before.get(q, defined) & defined
                    todo.append(q)

    def initial(self, args, history=True):
        args = tuple(args)
        check([literal(v) for v in args] == list(self.params.values()), "arguments")
        env = dict(zip(self.params, args))
        tags = {v: "arg" for v in env} if history else {}
        return state(self.entry, 0, env, tags)

    def step(self, s, history=True):
        p, i, values, labels = s
        if p is None:
            return None
        env = dict(values)
        tags = dict(labels) if history else {}
        check(not history or tags.keys() == env.keys(),
              "missing history; start a tagged execution at the entry")
        ins = self.blocks[p][i]
        op = ins[0]
        args = [env[v] if isinstance(v, str) else v for v in reads(ins)]
        if op == "ret":
            return state(None, ("return", args[0]), env, tags)
        if op == "jump":
            return state(ins[1], 0, env, tags)
        if op == "br":
            return state(ins[2] if args[0] else ins[3], 0, env, tags)
        try:
            env[ins[1]] = compute(op, *args)
        except OverflowError:
            return state(None, ("overflow", f"{p}.{i}"), env, tags)
        if history:
            tags[ins[1]] = f"{p}.{i}"
        return state(p, i+1, env, tags)


def compute(op, a, b=None):
    if op == "set":
        return a
    if op == "lt":
        return a < b
    n = {"add": int.__add__, "sub": int.__sub__, "mul": int.__mul__}[op](a, b)
    if not -LIMIT <= n < LIMIT:
        raise OverflowError
    return n


def state(p, i, env, tags):
    return p, i, tuple(sorted(env.items())), tuple(sorted(tags.items()))


def collect(g, inputs, history=True, budget=10000):
    """Return all reachable states for these inputs or fail, never a truncated set."""
    todo = deque(g.initial(args, history) for args in inputs)
    reached = set()
    while todo:
        s = todo.popleft()
        if s in reached:
            continue
        if len(reached) >= budget:
            raise RuntimeError("state budget exhausted; no exact closure returned")
        reached.add(s)
        nxt = g.step(s, history)
        if nxt is not None:
            todo.append(nxt)
    return reached
