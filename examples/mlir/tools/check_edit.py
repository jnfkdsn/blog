"""Inspect the three before-fold snapshots from check.py with the MLIR bindings."""
from pathlib import Path

from mlir import ir
from mlir.dialects import arith
from mlir.passmanager import PassManager

from interesting import result


def operations(module):
    module.operation.verify()
    fn, = module.body.operations
    if fn.operation.name != "func.func" or ir.StringAttr(fn.attributes["sym_name"]).value != "lookup":
        raise ValueError("expected @lookup")
    block, = fn.regions[0].blocks
    if len(block.arguments):
        raise ValueError("expected no arguments")
    return [op.operation for op in block.operations]


def inspect_edit(module, keep_seven):
    ops = operations(module)
    add, = [op for op in ops if op.name == "arith.addi"]
    ret = ops[-1]
    if ret.name != "func.return" or list(ret.operands) != [add.results[0]]:
        raise ValueError("return does not use the addition")

    # This fixed input has exactly one definition for each constant.
    constants = {}
    for op in ops:
        if op.name != "arith.constant":
            continue
        value = ir.IntegerAttr(op.attributes["value"]).value
        if value in constants or str(op.results[0].type) != "i32":
            raise ValueError("unexpected constant")
        constants[value] = op.results[0]
    if set(constants) != ({17, 7, 8} if keep_seven else {17, 8}) or len(ops) != len(constants) + 2:
        raise ValueError("unexpected definitions")
    if str(add.results[0].type) != "i32" or list(add.operands) != [constants[17], constants[8]]:
        raise ValueError("expected ordered inputs 17, 8")
    if keep_seven and list(constants[7].uses):
        raise ValueError("7 is still live")


def negative_control(text, swap):
    module = ir.Module.parse(text)
    add, ret = operations(module)[-2:]
    if swap:
        left, right = add.operands
        add.operands[0], add.operands[1] = right, left
        expected = "expected ordered inputs 17, 8"
    else:
        with ir.InsertionPoint(ret):
            ret.operands[0] = arith.ConstantOp(add.results[0].type, 25).result
        expected = "return does not use the addition"
    try:
        inspect_edit(module, True)
    except ValueError as exc:
        if str(exc) != expected:
            raise
    else:
        raise AssertionError("missed the incorrect edit")
    PassManager.parse("builtin.module(canonicalize)").run(module.operation)
    if result(str(module)) != 25:
        raise AssertionError("the negative control must still fold to 25")
    print(f"rejected before folding: {expected}; folded=25")


if __name__ == "__main__":
    with ir.Context(), ir.Location.unknown():
        for name in ("c", "cxx", "python"):
            text = Path(f"runs/{name}-before.mlir").read_text()
            keep = name != "python"
            inspect_edit(ir.Module.parse(text), keep)
            print(f"{name}: return <- addi(17, 8); 7 {'unused' if keep else 'erased'}")
        original = Path("runs/c-before.mlir").read_text()
        negative_control(original, True)
        negative_control(original, False)
