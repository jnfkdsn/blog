"""Three ways to miss a bug. TVM v0.20.0 with LLVM, first_build.py and loops.py."""
import numpy as np
import tvm
from tvm import relax, tir
from tvm.relax.dpl import is_op, wildcard, rewrite_call
from tvm.script import ir as I, relax as R, tir as T

from first_build import AffineRelu
from loops import Matmul, TARGET, vectorized


@I.ir_module
class RewriteInput:
    @R.function
    def main(x: R.Tensor((4,), "float32")):
        with R.dataflow():
            a = R.nn.relu(x)
            b = R.nn.relu(a)
            R.output(a, b)
        return a, b

    @R.function
    def negative(x: R.Tensor((4,), "float32")):
        with R.dataflow():
            a = R.negative(x)
            b = R.nn.relu(a)
            R.output(b)
        return b


@relax.transform.function_pass(opt_level=0)
class RemoveRepeatedRelu:
    def transform_function(self, func, mod, ctx):
        x = wildcard()
        inner = is_op("relax.nn.relu")(x)
        outer = is_op("relax.nn.relu")(inner)

        def replace(call, matched):
            print("Inner matched:", matched[inner].script().splitlines()[-1])
            return matched[inner]

        return rewrite_call(outer, replace, func)


@I.ir_module
class AcrossBoundary:
    @R.function
    def main(x: R.Tensor((4,), "float32")):
        with R.dataflow():
            a = R.nn.relu(x)
            R.output(a)
        b = R.nn.relu(a)
        return a, b


def compile_vm(mod):
    return relax.VirtualMachine(tvm.compile(mod, target=TARGET), tvm.cpu())


def address(a):
    t = a.handle.contents
    return t.data + t.byte_offset


def rewrite():
    print("[1] Before")
    print(RewriteInput.script())
    after = RemoveRepeatedRelu()(RewriteInput)
    print("Early")
    print(after.script())
    equal = tvm.ir.structural_equal
    assert not equal(RewriteInput["main"], after["main"])
    assert equal(RewriteInput["negative"], after["negative"])
    fields = after["main"].body.body.fields
    assert len(fields) == 2 and fields[0].same_as(fields[1])

    legal = relax.transform.LegalizeOps()(RewriteInput)
    print("Input to late pass")
    print(legal["main"].script())
    late = RemoveRepeatedRelu()(legal)
    print("Late pass unchanged:", equal(legal, late))
    assert equal(legal, late)

    boundary = RemoveRepeatedRelu()(AcrossBoundary)
    print("Across the block boundary")
    print(boundary.script())
    assert equal(boundary, AcrossBoundary)
    vms = [compile_vm(m) for m in (RewriteInput, after, late)]
    for values in ([-2, 0, 3, 8], [-1, -4, -2, -3], [1, 4, 2, 3],
                   [np.nan, np.inf, -np.inf, -0.0]):
        x = tvm.nd.array(np.array(values, "float32"))
        print("Input", values)
        ref = None
        for name, vm in zip(("before", "early", "late"), vms):
            pair = vm["main"](x)
            assert len(pair) == 2
            outputs = [a.numpy() for a in pair]
            outputs.append(vm["negative"](x).numpy())
            if ref is None:
                ref = outputs
                if np.all(np.isfinite(values)):
                    for a, expected in zip(outputs, (np.maximum(values, 0),
                                                     np.maximum(values, 0),
                                                     np.maximum(-x.numpy(), 0))):
                        np.testing.assert_array_equal(a, expected)
            for actual, expected in zip(outputs, ref):
                np.testing.assert_allclose(actual, expected, rtol=0, atol=0, equal_nan=True)
            print(name, "same output address:", address(pair[0]) == address(pair[1]),
                  "a, b, negative:", [v.tolist() for v in outputs])


    print("Observable aliasing test on fresh outputs")
    for name, vm, count in zip(("before", "early", "late"), vms, (2, 1, 2)):
        calls = []

        def log(_fn, callee, before, _result, *args):
            if before and not str(callee).startswith("vm.builtin."):
                calls.append(str(callee))

        vm.set_instrument(log)
        left, right = vm["main"](tvm.nd.array(np.array([-2, 0, 3, 8], "float32")))
        assert len(calls) == count
        left.copyfrom(np.full((4,), 9, "float32"))
        print(name, "calls", calls, "second after overwriting first", right.numpy().tolist())
        expected = [9] * 4 if name == "early" else [0, 0, 3, 8]
        np.testing.assert_array_equal(right.numpy(), expected)


def build_input():
    print("\n[2] One trace and two build inputs")
    sch = vectorized(7)
    print(sch.trace)
    rng = np.random.default_rng(8)
    a, b = [rng.integers(-3, 4, size=(32, 32)).astype("float32") for _ in range(2)]
    for name, mod in (("original", Matmul), ("scheduled", sch.mod)):
        print("Build", name)
        print(mod.script())
        lib = tir.build(mod, target=TARGET)
        c = tvm.nd.array(np.full_like(a, np.nan))
        lib["main"](tvm.nd.array(a), tvm.nd.array(b), c)
        np.testing.assert_array_equal(c.numpy(), a @ b)
        print("All 1024 elements agree.")


@I.ir_module
class RowBias:
    @R.function
    def main(x: R.Tensor((2, 3), "float32"), weight: R.Tensor((3, 2), "float32"),
             bias: R.Tensor((2,), "float32")):
        with R.dataflow():
            mm = R.matmul(x, weight)
            column = R.reshape(bias, (2, 1))
            added = R.add(mm, column)
            result = R.nn.relu(added)
            R.output(result)
        return result


@T.prim_func(private=True)
def wrong_add(mm: T.Buffer((T.int64(2), T.int64(2)), "float32"),
              bias: T.Buffer((T.int64(2),), "float32"),
              out: T.Buffer((T.int64(2), T.int64(2)), "float32")):
    T.func_attr({"tir.noalias": True})
    for i, j in T.grid(T.int64(2), T.int64(2)):
        with T.block("T_add"):
            vi, vj = T.axis.remap("SS", [i, j])
            out[vi, vj] = mm[vi, vj] + bias[vi]  # Deliberate error, square data only.


def locate():
    print("\n[3] One symptom, two causes")
    legalize = relax.transform.LegalizeOps()
    correct = legalize(AffineRelu)
    different_source = legalize(RowBias)
    different_implementation = tvm.IRModule(correct.functions)
    different_implementation.update_func(different_implementation.get_global_var("add"), wrong_add)
    for key in ("main", "matmul", "add", "relu"):
        same = tvm.ir.structural_equal(correct[key], different_implementation[key])
        print("After replacing add, structurally equal:", key, same)
        assert same == (key != "add")
    x = np.array([[1, -2, 3], [0, 1, -1]], "float32")
    w = np.array([[1, 0], [2, -1], [1, 2]], "float32")
    for label, source, mod in (("reference", AffineRelu, correct),
                               ("changed source", RowBias, different_source),
                               ("changed implementation", AffineRelu, different_implementation)):
        print(label, "source", source["main"].script())
        print("After LegalizeOps and any injected change")
        print(mod["main"].script())
        print(mod["add"].script())
        vm = compile_vm(mod)
        recorded = []

        def log(_fn, name, before, _ret, *args):
            if before and str(name) == "add":
                recorded.append(args[0].numpy())

        vm.set_instrument(log)
        for values in ([0.5, 0.5], [0.5, -0.5], [1, 4]):
            b = np.array(values, "float32")
            y = vm["main"](*map(tvm.nd.array, (x, w, b))).numpy()
            assert len(recorded) == 1
            mm = recorded.pop()
            np.testing.assert_array_equal(mm, x @ w)
            expected = np.maximum(mm + b, 0)
            ref_bias = b if mod is correct else b[:, None]
            np.testing.assert_array_equal(y, np.maximum(mm + ref_bias, 0))
            print("bias", values, "M[0,1]", mm[0, 1], "got", y.tolist(), "expected", expected.tolist())
            assert np.array_equal(y, expected) == (b[0] == b[1] or mod is correct)


if __name__ == "__main__":
    print("TVM", tvm.__version__, tvm.support.libinfo()["GIT_COMMIT_HASH"])
    rewrite()
    build_input()
    locate()
