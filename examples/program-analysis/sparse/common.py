"""Use the textbook parser, SSA builder, verifier and interpreter unchanged."""
from copy import deepcopy
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
TOY = HERE.parents[1] / "traditional"
sys.path.insert(0, str(TOY))

from toycc.driver import build_ssa, read_module
from toycc.analysis.dataflow import cfg, definition, dominance, operands, uses
from toycc.interpreter import View
from toycc.ir.ssa_ir import dump, run, verify
from toycc.transforms.scalar import prune, substitute

LO, HI = -(2**31), 2**31-1


def module():
    source = ((TOY / "programs/scalar.toy").read_text(encoding="utf-8")
              + "\n" + (HERE / "cases.toy").read_text(encoding="utf-8"))
    _, fns = read_module(source)
    result = build_ssa(fns)
    for name in result:
        verify(fns[name], result[name])
    return fns, result


def observe(name, ir, args, *, program=None):
    # One deepcopy preserves shared cells across views.
    actual = deepcopy(args)
    # The tested function replaces its old body. Its callees stay available.
    bodies = dict(program or {})
    bodies[name] = ir
    result, log, path = run(bodies, name, *actual)
    cells = tuple(tuple(a.cells) for a in actual if isinstance(a, View))
    return (result, tuple(log), cells), path


def compare(name, fn, original, edited, inputs, *, program=None):
    verify(fn, original)
    verify(fn, edited)
    count = 0
    for args in inputs:
        a = observe(name, original, args, program=program)[0]
        b = observe(name, edited, args, program=program)[0]
        if a != b:
            raise AssertionError((name, args, a, b))
        count += 1
    return count
