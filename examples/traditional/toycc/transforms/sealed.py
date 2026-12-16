"""Chapter 13. Demand-driven SSA with a stream of blocks and seal events."""
from toycc.analysis.dataflow import cfg
from toycc.ir.ssa_ir import Builder, rename_instruction, verify


def simplify(ir, log):
    """Easy-to-inspect alternative to maintaining a reverse list of phi users.
    All incoming edges are present. Substitute a trivial result everywhere and
    rescan. Mutual cycles on irreducible graphs may require stronger cleanup.
    """
    while True:
        choice = None
        for b, table in ir.phis.items():
            for v, incoming in table.items():
                others = set(incoming.values()) - {v}  # named definitions only
                if not others:
                    raise ValueError(f"no external input for {v}")
                if len(others) == 1:
                    choice = (b, v, others.pop())
                    break
            if choice:
                break
        if not choice:
            return
        b, old, new = choice
        log("replace", b, old, new)
        del ir.phis[b][old]
        del ir.types[old]

        def replace(v):
            return new if v == old else v

        for table in ir.phis.values():
            for args in table.values():
                for p in args:
                    args[p] = replace(args[p])
        for b, code in ir.graph.items():
            ir.graph[b] = [rename_instruction(inst, replace, lambda v: v) for inst in code]


class Reader(Builder):
    def __init__(self, fn, blocks, trace):
        super().__init__(fn, blocks)
        self.pred = {b: [] for b in blocks}
        self.latest = {b: {} for b in blocks}
        self.latest["A"].update({v: v for v in fn.params})
        self.pending = {b: {} for b in blocks}
        self.sealed, self.filled = set(), set()
        self.trace = trace

    def log(self, *event):
        if self.trace is not None:
            self.trace.append(event)

    def write(self, b, v):
        name = self.fresh(v)
        self.latest[b][v] = name
        return name

    def read(self, b, v):
        if v in self.latest[b]:
            return self.latest[b][v]
        if b in self.sealed:
            if not self.pred[b]:
                raise ValueError(f"no reaching definition for {v}")
            if len(self.pred[b]) == 1:
                value = self.read(self.pred[b][0], v)
                self.latest[b][v] = value
                return value
        # Cache the result BEFORE following the backedge.
        result = self.write(b, v)
        self.ir.phis[b][result] = {}
        self.log("reserve", b, v, result)
        if b in self.sealed:
            self.complete(b, v, result)
        else:
            self.pending[b][v] = result
        return result

    def complete(self, b, v, result):
        args = self.ir.phis[b][result]
        for p in self.pred[b]:
            args[p] = self.read(p, v)
            self.log("input", b, result, p, args[p])

    def seal(self, b):
        if b in self.sealed:
            raise ValueError("already sealed")
        self.sealed.add(b)
        self.log("seal", b)
        # A subsequent local write may already have changed latest[b][v].
        for v, result in self.pending[b].items():
            self.complete(b, v, result)
        self.pending[b].clear()

    def fill(self, b, code, targets):
        if b in self.filled:
            raise ValueError("already filled")
        for inst in code:
            step = rename_instruction(inst, lambda v: self.read(b, v), lambda v: self.write(b, v))
            self.ir.graph[b].append(step)
        self.filled.add(b)
        self.log("fill", b)
        for s in targets:
            if s in self.sealed:
                raise ValueError("new predecessor of a sealed block")
            self.pred[s].append(b)


def construct(fn, order=None, trace=None):
    # The replay harness knows the final graph. Reader only sees incoming
    # edges published so far and notification when the last arrives.
    blocks, pred, succ = cfg(fn.graph)
    reader = Reader(fn, blocks, trace)
    reader.seal("A")
    for b in (blocks if order is None else order):
        reader.fill(b, blocks[b], succ[b])
        for s in succ[b]:
            if len(reader.pred[s]) == len(pred[s]):
                reader.seal(s)
    if reader.filled != set(blocks) or reader.sealed != set(blocks):
        raise ValueError("missing block or predecessor")
    simplify(reader.ir, reader.log)
    verify(fn, reader.ir)
    return reader.ir
