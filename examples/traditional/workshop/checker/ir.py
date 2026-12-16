"""Check transformed SSA or a virtual machine program without the original CFG."""
from collections import defaultdict

from checker.graph import ARITY, END, fields, kind, name, require, walk

ENDS = set(END) | {"jl"}
ARITIES = {**ARITY, "addr": 4, "load": 3, "store": 3, "jl": 5}


def writes(row):
    if row[0] == "parallel":
        return [d for d, x in row[1:]]
    return [] if row[0] in ENDS | {"store"} else row[1:2]


def reads(row):
    op = row[0]
    if op == "parallel":
        return [x for d, x in row[1:]]
    if op == "jl":
        return row[1:3]
    if op == "jump":
        return []
    if op in ENDS:
        return row[1:2]
    return row[1:] if op == "store" else row[2:]


class Program:
    def __init__(self, ir, machine=False):
        fields(ir, ["entry", "params", "blocks"] + ([] if machine else ["phis"]), "program")
        self.entry, self.blocks = ir["entry"], ir["blocks"]
        self.machine = machine
        self.phis = ir.get("phis", {})
        require(isinstance(self.blocks, dict) and name(self.entry) and self.entry in self.blocks,
                "entry must name an existing block")
        require(isinstance(self.phis, dict) and self.phis.keys() <= self.blocks.keys(),
                "phis must name existing blocks")
        self.params = {}
        require(isinstance(ir["params"], list), "expected parameter list")
        for pair in ir["params"]:
            require(isinstance(pair, list) and len(pair) == 2 and name(pair[0])
                    and pair[0] not in self.params and pair[1] in ("i32", "bool", "view"),
                    f"bad parameter {pair!r}")
            self.params[pair[0]] = pair[1]
        self.views = {v for v, t in self.params.items() if t == "view"}
        self.args = [x for v in self.params for x in ([v, v + ".len"] if v in self.views else [v])]
        require(len(set(self.args)) == len(self.args), "reserved view length name in parameters")
        self.succ, self.pred = {}, {b: set() for b in self.blocks}
        self._control()
        self._data()

    def _control(self):
        for b, code in self.blocks.items():
            require(name(b) and isinstance(code, list) and code, f"{b}: empty block or label")
            for i, row in enumerate(code, 1):
                at = f"{b}:{i}"
                require(isinstance(row, list) and row and name(row[0]), f"{at}: bad row")
                op = row[0]
                if op == "parallel":
                    require(self.machine and len(row) > 1 and all(
                        isinstance(p, list) and len(p) == 2 for p in row[1:]),
                        f"{at}: expected machine parallel [destination,source] pairs")
                else:
                    require(ARITIES.get(op) == len(row) and (op != "jl" or self.machine),
                            f"{at}: bad instruction {row!r}")
                require((op in ENDS) == (i == len(code)), f"{at}: misplaced or missing terminator")
            term = code[-1]
            dest = term[-2:] if term[0] in ("jl", "br") else term[1:] if term[0] == "jump" else []
            for t in dest:
                require(name(t) and t in self.blocks and t != self.entry and b not in self.pred[t],
                        f"{b}: invalid, duplicate or entry successor {t!r}")
                self.pred[t].add(b)
            self.succ[b] = dest
        require(walk(self.succ, self.entry) == self.blocks.keys(), "remove unreachable blocks")
        # Test dominance by omitting a vertex, independently of the requested idom algorithm.
        self.strict = {b: self.blocks.keys() - walk(self.succ, self.entry, {b}) for b in self.blocks}

    def check_idom(self, actual):
        fields(actual, self.blocks, "idom after rewrite")
        for b in self.blocks:
            above = {p for p in self.blocks if b in self.strict[p]}
            nearest = next((p for p in above if not self.strict[p] & above), None)
            require(actual[b] == nearest, f"{b}: stale idom? expected {nearest}, got {actual[b]}")

    def _data(self):
        # A use in the middle of a block must be covered even on the first visit.
        defs = defaultdict(set)
        types = dict(self.params)
        linked = defaultdict(set)
        early = []
        reserved = set(self.args) - self.params.keys()
        for v in self.params:
            defs[v].add(self.entry)

        def constrain(x, t):
            if name(x):
                require(x not in reserved, f"{at}: {x} is an implicit length")
                got = types.setdefault(x, t) if t else types.get(x)
            else:
                got = kind(x)
                require(got, f"{at}: invalid operand {x!r}")
            require(not t or t == got, f"{at}: expected {t}, got {got} for {x}")

        def define(d):
            require(name(d) and d not in reserved | self.views, f"{at}: invalid destination {d!r}")
            require(self.machine or d not in defs, f"{at}: repeated SSA definition {d}")
            defs[d].add(b)
            local.add(d)

        def copy(d, x):
            constrain(x, None)
            if name(x):
                linked[d].add(x)
                linked[x].add(d)
            else:
                constrain(d, kind(x))

        exits, edge_uses = {}, []
        for b, code in self.blocks.items():
            local = set(self.params) if b == self.entry else set()
            at = f"{b}:phi"
            phis = self.phis.get(b, [])
            require(isinstance(phis, list) and (not phis or b != self.entry), f"{at}: invalid list")
            for row in phis:
                require(isinstance(row, list) and len(row) == 3 and name(row[0]), f"{at}: bad phi")
                _, d, sources = row
                define(d)
                fields(sources, self.pred[b], f"{at} {d} predecessors")
                for p, x in sources.items():
                    copy(d, x)
                    edge_uses.append((p, x, f"{p}->{b}:phi {d}"))
            for i, row in enumerate(code, 1):
                op, at = row[0], f"{b}:{i}"
                for x in reads(row):
                    if name(x) and x not in local:
                        early.append((b, x, at))
                for d in writes(row):
                    define(d)
                if op in ("parallel", "set"):
                    for d, x in (row[1:] if op == "parallel" else [row[1:]]):
                        copy(d, x)
                    require(len(set(writes(row))) == len(writes(row)), f"{at}: repeated copy target")
                else:
                    needs = {"addr": ["view", "i32"], "load": ["ptr"], "store": ["ptr", "i32"],
                             "br": ["bool"]}.get(op, ["i32"] * len(reads(row)))
                    for x, t in zip(reads(row), needs):
                        constrain(x, t)
                    if writes(row):
                        constrain(row[1], {"lt": "bool", "addr": "ptr"}.get(op, "i32"))
            exits[b] = local
        for d in list(linked):
            if d not in linked:
                continue
            group = walk(linked, d)
            ts = {types[x] for x in group if x in types}
            require(len(ts) == 1 and "view" not in ts, f"incompatible copies: {sorted(group)}")
            for x in group:
                del linked[x]
        for p, x, where in edge_uses:
            if name(x) and x not in exits[p]:
                early.append((p, x, where))
        for b, x, where in early:
            require(b not in walk(self.succ, self.entry, defs[x]),
                    f"{where}: first read of {x} can occur without definition")

    def operands(self, row):
        values = {x for x in reads(row) if name(x)}
        if row[0] == "addr":
            values.add(row[2] + ".len")
        return values
