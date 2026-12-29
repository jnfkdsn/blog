"""Reduce a deliberately small Arith fragment to xDSL SMT, then interpret it in Z3."""
from pathlib import Path
import sys
from xdsl.context import Context
from xdsl.parser import Parser
from xdsl.dialects import arith, builtin, func, smt
import z3

HERE = Path(__file__).resolve().parent
OUT = HERE / "runs" / "proof"


class Query:
    def __init__(self, width):
        self.w = width
        self.bv = smt.BitVectorType(width)
        self.ops = []

    def emit(self, op):
        self.ops.append(op)
        result, = op.results
        return result

    def var(self, name):
        return self.emit(smt.DeclareFunOp(self.bv, name))

    def const(self, x):
        return self.emit(smt.BvConstantOp(x % (1 << self.w), self.bv))

    def neg(self, b):
        return self.emit(smt.NotOp(b))

    def lt(self, a, b):
        # Different signs: look at a. Same sign: a-b fits in w signed bits.
        mask = self.const(1 << (self.w - 1))

        def negative(x):
            bit = self.emit(smt.BVAndOp(x, mask))
            return self.emit(smt.EqOp(bit, mask))
        left, right = negative(a), negative(b)
        same = self.emit(smt.EqOp(left, right))
        delta = self.emit(smt.BVAddOp(a, self.emit(smt.BVNegOp(b))))
        return self.emit(smt.IteOp(same, negative(delta), left))

    def clamp(self, x, lo, hi):
        a = self.emit(smt.IteOp(self.lt(x, lo), lo, x))
        return self.emit(smt.IteOp(self.lt(a, hi), a, hi))

    def lower(self, file, x):
        # Fail closed. Only the single-block, one-argument i4 -> i1 slice used here.
        ctx = Context()
        for dialect in (builtin.Builtin, arith.Arith, func.Func):
            ctx.load_dialect(dialect)
        module = Parser(ctx, file.read_text()).parse_module()
        module.verify()
        f, = module.ops
        if not isinstance(f, func.FuncOp) or f.sym_name.data != "sample" or self.w != 4:
            raise ValueError("expected @sample at width 4")
        block, = f.body.blocks
        arg, = block.args
        if arg.type != builtin.IntegerType(4):
            raise ValueError("expected i4 input")
        env = {arg: x}
        for op in block.ops:
            args = [env[v] for v in op.operands]
            if isinstance(op, func.ReturnOp):
                result, = args
                if result.type != smt.BoolType():
                    raise ValueError("expected boolean output")
                return result
            value, = op.results
            if isinstance(op, arith.ConstantOp) and value.type == builtin.i1:
                term = self.emit(smt.ConstantBoolOp(bool(op.value.value.data)))
            elif isinstance(op, arith.ConstantOp) and value.type == builtin.IntegerType(4):
                term = self.const(op.value.value.data)
            elif isinstance(op, arith.CmpiOp) and op.predicate.value.data == 2 and op.lhs.type == builtin.IntegerType(4):
                term = self.lt(*args)
            elif isinstance(op, (arith.MinSIOp, arith.MaxSIOp)) and value.type == builtin.IntegerType(4):
                a, b = args
                yes, no = (a, b) if isinstance(op, arith.MinSIOp) else (b, a)
                term = self.emit(smt.IteOp(self.lt(a, b), yes, no))
            else:
                raise ValueError(f"unmodeled operation or type: {op}")
            env[value] = term
        raise ValueError("missing return")

    def solve(self, name, bad, want):
        module = builtin.ModuleOp([*self.ops, smt.AssertOp(bad)])
        module.verify()
        stem = OUT / f"{name}-{self.w}"
        stem.with_suffix(".mlir").write_text(str(module) + "\n")
        solver, symbols = interpret(module)
        stem.with_suffix(".smt2").write_text(solver.to_smt2())
        status = str(solver.check())
        if status != want:
            raise RuntimeError((name, status, want))
        print(self.w, name, status, end="")
        if status == "sat":
            m = solver.model()
            values = [m.eval(s, model_completion=True).as_signed_long() for s in symbols.values()]
            print(" ", dict(zip(symbols, values)), end="")
            replay(name, *values)
        print()


def interpret(module):
    """Connect only the SMT operations that we emitted to their Z3 meanings."""
    solver, env, symbols = z3.Solver(), {}, {}
    primitives = {
        "smt.bv.and": lambda a, b: a & b, "smt.bv.add": lambda a, b: a + b,
        "smt.bv.neg": lambda a: -a, "smt.eq": lambda a, b: a == b,
        "smt.ite": z3.If, "smt.not": z3.Not, "smt.and": z3.And,
    }
    for op in module.ops:
        args = [env[v] for v in op.operands]
        if isinstance(op, smt.AssertOp):
            solver.add(*args)
            continue
        result, = op.results
        if isinstance(op, smt.DeclareFunOp):
            name = op.properties["namePrefix"].data
            if name in symbols:
                raise ValueError("symbol collision")
            term = symbols[name] = z3.BitVec(name, result.type.width.data)
        elif isinstance(op, smt.BvConstantOp):
            term = z3.BitVecVal(op.properties["value"].value.data, result.type.width.data)
        elif isinstance(op, smt.ConstantBoolOp):
            term = z3.BoolVal(bool(op.properties["value"].value.data))
        else:
            term = primitives[op.name](*args)
        env[result] = term
    return solver, symbols


def replay(name, x, lo=None, hi=None, t=None):
    # Mathematical integers. In particular the strict transfer mutant means
    # y < hi, with no wrapping hi-1.
    if name == "pair-mutant":
        assert min(max(x, -2), 3) < 4
        return
    assert lo <= hi
    y = min(max(x, lo), hi)
    if name == "relaxed":
        assert hi <= t and not y < t
    elif name == "too-tight":
        assert y >= hi
    else:
        raise ValueError(name)


def rules(width):
    for name in ("strict", "relaxed", "bound", "too-tight"):
        q = Query(width)
        x, lo, hi = map(q.var, ("x", "l", "u"))
        y = q.clamp(x, lo, hi)
        tests = [q.neg(q.lt(hi, lo))]
        if name in ("strict", "relaxed"):
            t = q.var("t")
            tests += [q.lt(hi, t) if name == "strict" else q.neg(q.lt(t, hi)),
                      q.neg(q.lt(y, t))]
        else:
            tests += [q.lt(hi, y) if name == "bound" else q.neg(q.lt(y, hi))]
        q.solve(name, q.emit(smt.AndOp(*tests)),
                "sat" if name in ("relaxed", "too-tight") else "unsat")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    # Check that changing the predicate cannot silently reuse the signed model.
    other = OUT / "unsigned.mlir"
    other.write_text((HERE / "clip.mlir").read_text().replace("cmpi slt,", "cmpi ult,"))
    q = Query(4)
    try:
        q.lower(other, q.var("x"))
    except ValueError as error:
        if "unmodeled" not in str(error):
            raise
        print("unsigned: rejected")
    else:
        raise RuntimeError("unexpected support for unsigned predicate")
    for w in (4, 8, 32):
        rules(w)
    for name, expected in [("pair", "unsat"), ("pair-mutant", "sat")]:
        q = Query(4)
        x = q.var("x")
        before = q.lower(HERE / "clip.mlir", x)
        folder = Path(sys.argv[1]) if sys.argv[1:] else HERE / "results"
        after = q.lower(folder / (name + ".mlir"), x)
        q.solve(name, q.neg(q.emit(smt.EqOp(before, after))), expected)
