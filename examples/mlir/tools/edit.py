"""Use MLIR's official Python bindings on the output of Expand."""
from pathlib import Path
import sys

from mlir import ir
from mlir.dialects import arith
from mlir.passmanager import PassManager


def rejected(op):
    try:
        op.verify()
    except RuntimeError as exc:
        if "invalid" not in str(exc):
            raise
        return "invalid"
    raise AssertionError("expected the wrapper to be invalid")


with ir.Context(), ir.Location.unknown():
    m = ir.Module.parse(Path(sys.argv[1]).read_text())
    before = str(m)
    first = m.body.operations[0].operation
    PassManager.parse("builtin.module()").run(m.operation)
    if str(m) != before:
        raise RuntimeError("empty pipeline changed the module")
    print("empty pipeline: same text, saved function", rejected(first))
    fn = m.body.operations[0].operation
    child = fn.regions[0].blocks[0].operations[2].operation
    PassManager.parse("func.func()").run(fn)
    print("function root", fn.verify(), "saved add", rejected(child))
    block = fn.regions[0].blocks[0]
    addition = block.operations[2].operation
    if addition.name != "arith.addi":
        raise ValueError("expected the two constants and add from expanded.mlir")
    old = addition.operands[1].owner
    # Move the unused probe out of the block, then put it back and use it.
    with ir.InsertionPoint(addition):
        probe = arith.ConstantOp(ir.IntegerType.get_signless(32), 8).operation
    probe.detach_from_parent()
    print("detached", probe.name)
    ir.InsertionPoint(addition).insert(probe)
    addition.operands[1] = probe.results[0]
    if list(old.results[0].uses):
        raise ValueError("unexpected live use")
    old.erase()
    print("erased", rejected(old))
    m.operation.verify()
    if sys.argv[2:] == ["--trace-edit"]:
        print(m, file=sys.stderr)
    PassManager.parse("builtin.module(canonicalize)").run(m.operation)
    print("saved function", rejected(fn))
    print("reacquired", m.body.operations[0].operation.name)
print("outside scope", m.operation.verify())
print(m)
