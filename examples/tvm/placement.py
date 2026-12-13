"""One output column from matmul, two from add. TVM v0.20.0 + LLVM CPU."""
import math
import re

import numpy as np
import tvm
from tvm import relax, tir
from tvm.relax.dpl import is_op, wildcard
from tvm.relax.backend.utils import has_leaking_intermediate_variables
from tvm.script import ir as I, relax as R

from fusion import OneColumn, ReturnMM, ReturnAdded


@I.ir_module
class LongDot:
    @R.function
    def main(x: R.Tensor((2, 64), "float32"), weight: R.Tensor((64, 1), "float32"),
             bias: R.Tensor((2,), "float32")):
        with R.dataflow():
            mm = R.matmul(x, weight)
            added = R.add(mm, bias)
            result = R.nn.relu(added)
            R.output(result)
        return result


def partition(mod):
    mm = is_op("relax.matmul")(wildcard(), wildcard())
    added = is_op("relax.add")(mm, wildcard())
    pattern = is_op("relax.nn.relu")(added)
    rule = relax.transform.FusionPattern(
        "course.affine_relu", pattern,
        check=lambda ctx: not has_leaking_intermediate_variables(ctx))
    groups = relax.transform.FuseOpsByPattern([rule], annotate_codegen=False)(mod)
    assert relax.analysis.well_formed(groups)
    return groups


def joined(mod):
    groups = partition(mod)
    return relax.transform.FuseTIR()(relax.transform.LegalizeOps()(groups))


def place(mod, level):
    name, = [g.name_hint for g, fn in mod.functions.items() if isinstance(fn, tir.PrimFunc)]
    sch = tir.Schedule(mod)
    sch.compute_inline(sch.get_block("T_add", func_name=name))
    final = sch.get_block("compute", func_name=name)
    product = sch.get_block("matmul", func_name=name)
    row, col = sch.get_loops(final)
    sch.compute_at(product, (row, col)[level])
    # All loops surrounding this block are rectangular, with no guard.
    extents = [int(sch.get(loop).extent) for loop in sch.get_loops(product)]
    print("TIR matmul extents", extents, "updates", math.prod(extents))
    print(sch.mod[name].script())
    assert tvm.ir.structural_equal(sch.mod["main"], mod["main"])
    return sch.mod


def llvm_body(exe):
    ir = next(m.get_source("ll") for m in exe.mod.imported_modules if m.type_key == "llvm")
    body, = re.findall(r"^define [^\n]*_compute_\(.*?^}", ir, re.M | re.S)
    print("LLVM compute body (debug intrinsics omitted)")
    print("\n".join(line for line in body.splitlines() if "@llvm.dbg." not in line))


@tvm.instrument.pass_instrument
class Scratch:
    def run_after_pass(self, mod, info):
        if info.name in ("tir.PlanAndUpdateBufferAllocationLocation", "tir.CompactBufferAllocation"):
            for line in mod.script().splitlines():
                if "matmul_intermediate = T.alloc_buffer" in line:
                    print(info.name, line.strip())


def check(mod, inputs, expected_calls):
    assert relax.analysis.well_formed(mod)
    with tvm.transform.PassContext(instruments=[Scratch()]):
        exe = tvm.compile(mod, target="llvm -num-cores=1")
    vm = relax.VirtualMachine(exe, tvm.cpu())
    calls = []

    def record(_fn, name, before, _ret, *args):
        if before and not str(name).startswith("vm.builtin."):
            calls.append(str(name))

    vm.set_instrument(record)
    for x, weight, bias in inputs:
        calls.clear()
        result = vm["main"](*map(tvm.nd.array, (x, weight, bias)))
        np.testing.assert_array_equal(result.numpy(), np.maximum(x @ weight + bias, 0))
        assert len(calls) == expected_calls
    print("numerical calls per run", calls, "correct cases", len(inputs))
    if expected_calls == 1:
        llvm_body(exe)


def test_inputs(k):
    rng = np.random.default_rng(4)
    cases = []
    if k == 3:
        cases.append((np.array([[1, -2, 3], [0, 1, -1]], "float32"),
                      np.array([[1], [2], [1]], "float32"),
                      np.array([0.5, -0.5], "float32")))
    for _ in range(10):
        cases.append(tuple(rng.integers(-4, 5, size=shape).astype("float32")
                           for shape in [(2, k), (k, 1), (2,)]))
    return cases


if __name__ == "__main__":
    info = tvm.support.libinfo()
    print(tvm.__version__, info["GIT_COMMIT_HASH"], "LLVM", info["LLVM_VERSION"])
    for model in (ReturnMM, ReturnAdded):
        assert tvm.ir.structural_equal(model, partition(model))
        print(model.__name__, "unchanged by guarded pattern")
    for model, k in ((OneColumn, 3), (LongDot, 64)):
        inputs = test_inputs(k)
        print("\n==", model.__name__, "K =", k, "==")
        print("[1] zero")
        check(relax.get_pipeline("zero")(model), inputs, 2)
        print("[2] grouped")
        grouped = joined(model)
        print(grouped.script())
        check(grouped, inputs, 1)
        for level, label in enumerate(("[3] row", "[4] column")):
            print(label)
            check(place(grouped, level), inputs, 1)
