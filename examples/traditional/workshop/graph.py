"""Verifier and bounded replay for small scalar graphs. No compiler dependencies."""
from collections import defaultdict
from operator import add, sub, mul, lt


END = {"jump": 2, "br": 4, "ret": 2}
ARITY = {**END, "set": 3, "call": 3, "add": 4, "sub": 4, "mul": 4, "lt": 4}
BINARY = {"add": add, "sub": sub, "mul": mul, "lt": lt}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def fields(obj, keys, where):
    require(isinstance(obj, dict), f"{where}: expected an object")
    missing, extra = set(keys) - obj.keys(), obj.keys() - set(keys)
    require(not missing and not extra,
            f"{where}: missing {sorted(missing)}, unexpected {sorted(extra)}")


def name(s):
    return isinstance(s, str) and bool(s.strip())


def kind(x):
    if type(x) is bool:
        return "bool"
    if type(x) is int and -(2**31) <= x < 2**31:
        return "i32"
    return None


def inputs(inst):
    if inst[0] == "jump":
        return []
    if inst[0] in END:
        return inst[1:2]
    return inst[2:]


def walk(edges, start, stop=()):
    """Include the first stopping vertex but never cross it."""
    seen, todo = set(), [start]
    while todo:
        b = todo.pop()
        if b not in seen:
            seen.add(b)
            if b not in stop:
                todo.extend(edges[b])
    return seen


class Graph:
    """Check all block shapes, then reason only about structurally reachable blocks."""

    def __init__(self, raw):
        fields(raw, ["entry", "params", "blocks"], "graph")
        self.entry = raw["entry"]
        blocks = raw["blocks"]
        require(isinstance(blocks, dict) and name(self.entry) and self.entry in blocks,
                "graph.entry: expected an existing block name")
        require(isinstance(raw["params"], list), "graph.params: expected [[name,type], ...]")
        self.params = {}
        for pair in raw["params"]:
            require(isinstance(pair, list) and len(pair) == 2 and name(pair[0])
                    and pair[1] in ("i32", "bool") and pair[0] not in self.params,
                    f"graph.params: invalid or repeated parameter {pair!r}")
            self.params[pair[0]] = pair[1]
        edges = {}
        for b, code in blocks.items():
            require(name(b) and isinstance(code, list) and code, f"{b}: empty block or label")
            for i, inst in enumerate(code, 1):
                require(isinstance(inst, list) and inst and name(inst[0])
                        and ARITY.get(inst[0]) == len(inst), f"{b}:{i}: bad instruction {inst!r}")
                op = inst[0]
                require((op in END) == (i == len(code)), f"{b}:{i}: expected exactly one final terminator")
                if op not in END:
                    require(name(inst[1]), f"{b}:{i}: expected destination name")
                for x in inputs(inst):
                    require(name(x) or kind(x), f"{b}:{i}: bad operand {x!r}")
            end = code[-1]
            targets = end[2:] if end[0] == "br" else end[1:] if end[0] == "jump" else []
            for target in targets:
                require(name(target) and target in blocks, f"{b}: missing target {target!r}")
                require(target != self.entry, f"{b}: add a separate entry before a loop header")
            require(len(set(targets)) == len(targets), f"{b}: split parallel edges first")
            edges[b] = targets

        reached = walk(edges, self.entry)
        self.code = {b: code for b, code in blocks.items() if b in reached}
        self.succ = {b: edges[b] for b in self.code}
        self.pred = {b: set() for b in self.code}
        for b, targets in self.succ.items():
            for s in targets:
                self.pred[s].add(b)
        self.last = {b: {} for b in self.code}
        self.early = {b: set() for b in self.code}
        self.check_operands()

    def check_operands(self):
        # Collect type constraints. A copy equates two types, even across blocks.
        ty, copies = dict(self.params), defaultdict(set)

        def expect(x, expected):
            actual = ty.setdefault(x, expected) if name(x) else kind(x)
            require(actual == expected, f"{b}:{i}: expected {expected} for {x!r}, got {actual}")

        for b, code in self.code.items():
            for i, inst in enumerate(code, 1):
                op = inst[0]
                for x in inputs(inst):
                    if name(x) and x not in self.last[b]:
                        self.early[b].add(x)
                    if op != "set":
                        expect(x, "bool" if op == "br" else "i32")
                if op in END:
                    continue
                v = inst[1]
                self.last[b][v] = i
                if op == "set" and name(inst[2]):
                    copies[v].add(inst[2])
                    copies[inst[2]].add(v)
                elif op == "set":
                    expect(v, kind(inst[2]))
                else:
                    expect(v, "bool" if op == "lt" else "i32")
        for v in list(copies):
            if v not in copies:
                continue
            group = walk(copies, v)
            require(len({ty[x] for x in group if x in ty}) <= 1, f"incompatible copies: {sorted(group)}")
            for x in group:
                del copies[x]
        for b, reads in self.early.items():
            for v in sorted(reads - self.params.keys()):
                stops = {k for k in self.code if v in self.last[k]}
                # A definition later in b cannot repair an earlier read.
                require(b not in walk(self.succ, self.entry, stops),
                        f"{b}: a path reaches the first read of {v} without a definition")


def execute(graph, args, ssa=None):
    """Interpret a checked graph, taking all phi inputs from the same old state."""
    require(isinstance(args, list) and [kind(x) for x in args] == list(graph.params.values()),
            f"wrong arguments {args!r} for {graph.params}")
    env = dict(zip(graph.params, args))
    calls, path = [], []
    code, phis = (ssa["blocks"], ssa["phis"]) if ssa is not None else (graph.code, {})
    prev, b = None, graph.entry

    def read(x):
        return env[x] if name(x) else x

    def finish(result):
        return {"result": result, "calls": calls}, path

    for _ in range(10000):
        path.append(b)
        env.update({out: env[edges[prev]] for _, out, edges in phis.get(b, [])})
        for inst in code[b]:
            op = inst[0]
            if op == "ret":
                return finish(read(inst[1]))
            if op == "br":
                prev, b = b, inst[2] if read(inst[1]) else inst[3]
                break
            if op == "jump":
                prev, b = b, inst[1]
                break
            x = read(inst[2])
            if op == "call":
                calls.append(x)
            elif op in BINARY:
                x = BINARY[op](x, read(inst[3]))
                if kind(x) is None:
                    return finish("overflow")
            env[inst[1]] = x
    raise ValueError(f"step limit (10000 block visits) on {args!r}, last blocks {path[-6:]}, inconclusive")


def replay(graph, tests, ssa=None, trace=False):
    require(isinstance(tests, list) and tests, "supply at least one test")
    paths = []
    for test in tests:
        fields(test, ["args", "result", "calls"], "test")
        require((kind(test["result"]) == "i32" or test["result"] == "overflow")
                and isinstance(test["calls"], list) and all(kind(v) == "i32" for v in test["calls"]),
                f"bad observation {test!r}")
        expected = {k: test[k] for k in ("result", "calls")}
        got, path = execute(graph, test["args"], ssa)
        if trace:
            print(f"  {test['args']}  {' -> '.join(path)}  {got}")
        require(got == expected, f"{test['args']}: expected {expected}, got {got}, path {path[:20]}")
        paths.append(path)
    return paths
