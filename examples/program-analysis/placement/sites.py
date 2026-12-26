"""Normalized evaluation sites for t = x+1. One use or one kill per site.

Choose LO <= x < HI; the only assignments set x to a safe literal. A use
logs the result. Another add in N advances i and is not an evaluation of t.
"""
from dataclasses import dataclass
from support import Function, build, execute, cfg, HI, LO


@dataclass
class Sites:
    code: dict
    use: set
    kill: set

    def __post_init__(self):
        blocks, self.pred, self.succ = cfg(self.code)
        if set(blocks) != set(self.code) or self.pred["A"]:
            raise ValueError("use an entry without predecessors and reachable sites")
        if self.kill & self.use or not self.use | self.kill <= self.code.keys():
            raise ValueError("separate the evaluation and the assignment")
        can_exit = {b for b in self.code if not self.succ[b]}
        while True:
            more = {p for b in can_exit for p in self.pred[b]} - can_exit
            if not more:
                break
            can_exit |= more
        if set(blocks) != can_exit:
            raise ValueError("every site must have a path to an exit")
        for j, incoming in self.pred.items():
            if len(incoming) > 1:
                for b in incoming:
                    if (b in self.use | self.kill or len(self.pred[b]) != 1
                            or self.code[b] != [("jump", j)]):
                        raise ValueError("split every incoming edge of a join")


def graph(rows, use=(), kill=(), prefix=None):
    """A row is () for return, (successor,) or (test, yes, no)."""
    code = {}
    for b, row in rows.items():
        term = ({0: "ret", 1: "jump", 3: "br"}[len(row)], *row) if row else ("ret", "i")
        code[b] = list((prefix or {}).get(b, ())) + [term]
    _, pred, _ = cfg(code)
    for j, incoming in pred.items():
        if len(incoming) < 2:
            continue
        for p in incoming:
            edge = p + j
            if edge in code:
                raise ValueError("ambiguous synthetic node name")
            term = code[p][-1]
            i = 2 if term[0] == "br" else 1
            code[p][-1] = term[:i] + tuple(edge if s == j else s for s in term[i:])
            code[edge] = [("jump", j)]
    return Sites(code, set(use), set(kill))


def shapes():
    loop = {"H": [("lt", "again", "i", "v3")], "N": [("add", "i", "i", 1)]}
    branch = {"A": ("v1", "P", "R"), "P": ("L",), "L": ("J",),
              "R": ("v2", "J", "K"), "K": ("W",), "W": ("Z",),
              "J": ("U",), "U": ("H",), "H": ("again", "B", "Z"),
              "B": ("N",), "N": ("H",), "Z": ()}
    cycle = {"A": ("H",), "H": ("again", "B", "W"), "B": ("N",), "N": ("H",),
             "W": ("Z",), "Z": ()}
    wait = {"A": ("v1", "L", "P"), "L": ("M",), "P": ("v2", "C", "D"),
            "C": ("J",), "D": ("J",), "J": ("M",), "M": ("U",), "U": ("Z",), "Z": ()}
    bypass = {"A": ("v1", "L", "R"), "L": ("J",), "R": ("J",),
              "J": ("v2", "U", "Z"), "U": ("Z",), "Z": ()}
    return {
        "mixed": graph(branch, "LUBW", "K", dict(loop, P=[("call", "log", -1)])),
        "exit-use": graph(cycle, "BW", prefix=loop),
        "zero-trip": graph(cycle, "B", prefix=loop),
        "bypass": graph(bypass, "LU"),
        "wait": graph(wait, "LU", "C"),
        "relay": graph(wait, "DU", "C"),
    }


@dataclass
class Plan:
    save: set
    replace: set

    def prepare(self, g):
        if not self.save <= g.code.keys() or not self.replace <= g.use:
            raise ValueError("unknown placement")
        # A cache is invalid initially and after each assignment. Search for
        # any path with an invalid reload, including a first trip around a loop.
        work, seen = [("A", False)], set()
        while work:
            b, full = work.pop()
            if (b, full) in seen:
                continue
            seen.add((b, full))
            full = full or b in self.save
            if b in self.replace and not full:
                raise ValueError("invalid reload at " + b)
            work.extend((q, full and b not in g.kill) for q in g.succ[b])
        blocks = {}
        for b, ops in g.code.items():
            block = [("set", "i", 0)] if b == "A" else []
            if b in self.save:
                block.append(("add", "h", "v0", 1))
            if b in g.use:
                if b not in self.replace:
                    block.append(("add", "t", "v0", 1))
                block.append(("call", "event", "h" if b in self.replace else "t"))
            if b in g.kill:
                block.append(("set", "v0", 0))
            blocks[b] = block + ops
        return build(Function(blocks, {"v0": "i32", "v1": "bool", "v2": "bool",
                                       "v3": "i32"}, "i32"))


def count(ir, path):
    return sum(1 for b in path for inst in ir.graph[b]
               if inst[0] == "add" and inst[1].startswith(("h.", "t.")))


def trial(ir, x, c, d, n):
    if not (LO <= x < HI and LO <= n <= HI):
        raise ValueError("total addition experiment")
    result, _, path = execute(ir, x, c, d, n)
    return result, count(ir, path), path
