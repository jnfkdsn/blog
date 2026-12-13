"""Follow graph fusion in TVM v0.20.0. Uses first_build.py in this directory."""
import numpy as np
import tvm
from tvm import relax
from tvm.script import ir as I, relax as R

from first_build import AffineRelu


@I.ir_module
class OneColumn:
    @R.function
    def main(x: R.Tensor((2, 3), "float32"), weight: R.Tensor((3, 1), "float32"),
             bias: R.Tensor((2,), "float32")):
        with R.dataflow():
            mm = R.matmul(x, weight)
            added = R.add(mm, bias)
            result = R.nn.relu(added)
            R.output(result)
        return result


@I.ir_module
class FullBias:
    @R.function
    def main(x: R.Tensor((2, 3), "float32"), weight: R.Tensor((3, 1), "float32"),
             bias: R.Tensor((2, 2), "float32")):
        with R.dataflow():
            mm = R.matmul(x, weight)
            added = R.add(mm, bias)
            result = R.nn.relu(added)
            R.output(result)
        return result


@I.ir_module
class ReturnMM:
    @R.function
    def main(x: R.Tensor((2, 3), "float32"), weight: R.Tensor((3, 2), "float32"),
             bias: R.Tensor((2,), "float32")):
        with R.dataflow():
            mm = R.matmul(x, weight)
            added = R.add(mm, bias)
            result = R.nn.relu(added)
            R.output(mm, result)
        return mm, result


@I.ir_module
class ReturnAdded:
    @R.function
    def main(x: R.Tensor((2, 3), "float32"), weight: R.Tensor((3, 2), "float32"),
             bias: R.Tensor((2,), "float32")):
        with R.dataflow():
            mm = R.matmul(x, weight)
            added = R.add(mm, bias)
            result = R.nn.relu(added)
            R.output(added, result)
        return added, result


@I.ir_module
class Diamond:
    @R.function
    def main(x: R.Tensor((2, 3), "float32"), weight: R.Tensor((3, 2), "float32"),
             bias: R.Tensor((2,), "float32")):
        with R.dataflow():
            mm = R.matmul(x, weight)
            positive = R.nn.relu(mm)
            scaled = R.multiply(mm, bias)
            result = R.add(positive, scaled)
            R.output(result)
        return result


def inspect(model, expected, calls):
    transform = relax.transform
    print("\n==", model.__name__, "==")
    print(model["main"].script())
    legal = transform.LegalizeOps()(model)
    tagged = transform.AnnotateTIROpPattern()(legal)
    folded = transform.FoldConstant()(tagged)
    groups = transform.FuseOps()(folded)
    joined = transform.FuseTIR()(groups)
    if model is AffineRelu:
        print("[1] LegalizeOps")
        print(legal.script())
    print("[2] op_pattern")
    for name in sorted(g.name_hint for g in tagged.get_global_vars() if g.name_hint != "main"):
        print(name, int(tagged[name].attrs["op_pattern"]))
    if model in (OneColumn, FullBias):
        print(tagged["add"].script())
    print("[3] FoldConstant unchanged:", tvm.ir.structural_equal(tagged, folded))
    print("[4] After FuseOps")
    print(groups.script())
    print("[5] FuseTIR")
    print(joined.script() if model is AffineRelu else joined["main"].script())
    assert tvm.ir.structural_equal(joined, relax.get_pipeline("zero")(model))
    executable = tvm.compile(joined, target="llvm -num-cores=1")
    vm = relax.VirtualMachine(executable, tvm.cpu())
    observed = []

    def record(_fn, name, before, _ret, *args):
        if before and not str(name).startswith("vm.builtin."):
            observed.append(str(name))

    vm.set_instrument(record)
    w = W[:, :1].copy() if model in (OneColumn, FullBias) else W
    b = np.tile(B, (2, 1)) if model is FullBias else B
    y = vm["main"](*map(tvm.nd.array, (X, w, b)))
    values = [y] if isinstance(y, tvm.nd.NDArray) else list(y)
    print("numerical calls:", observed)
    print("results:", [a.numpy().tolist() for a in values])
    assert observed == calls and len(values) == len(expected)
    for actual, reference in zip(values, expected):
        np.testing.assert_array_equal(actual.numpy(), reference)


if __name__ == "__main__":
    print("TVM", tvm.__version__, tvm.support.libinfo()["GIT_COMMIT_HASH"])
    X = np.array([[1, -2, 3], [0, 1, -1]], "float32")
    W = np.array([[1, 0], [2, -1], [1, 2]], "float32")
    B = np.array([0.5, -0.5], "float32")
    mm = X @ W
    added = mm + B
    y = np.maximum(added, 0)
    inspect(AffineRelu, [y], ["fused_matmul_add_relu"])
    inspect(OneColumn, [np.maximum(mm[:, :1] + B, 0)], ["matmul", "fused_add_relu"])
    inspect(FullBias, [np.maximum(mm[:, :1] + B, 0)], ["fused_matmul_add_relu"])
    inspect(ReturnMM, [mm, y], ["matmul", "fused_add_relu"])
    inspect(ReturnAdded, [added, y], ["fused_matmul_add", "relu"])
    inspect(Diamond, [np.maximum(mm, 0) + mm * B], ["fused_matmul_relu_multiply_add"])
