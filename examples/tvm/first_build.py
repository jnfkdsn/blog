"""Two CPU builds of a handwritten Relax module. TVM v0.20.0 with LLVM."""

import numpy as np
import tvm
from tvm import relax
from tvm.script import ir as I, relax as R


@I.ir_module
class AffineRelu:
    @R.function
    def main(
        x: R.Tensor((2, 3), "float32"),
        weight: R.Tensor((3, 2), "float32"),
        bias: R.Tensor((2,), "float32"),
    ) -> R.Tensor((2, 2), "float32"):
        with R.dataflow():
            mm = R.matmul(x, weight)
            added = R.add(mm, bias)
            result = R.nn.relu(added)
            R.output(result)
        return result


@tvm.instrument.pass_instrument
class ShowRewrite:
    """Observe main inside the first build without changing the module."""

    def run_after_pass(self, mod, info):
        if info.name == "CallTIRRewrite":
            print("\n[3] main after CallTIRRewrite")
            print(mod["main"].script())


def run(vm, x, w, b):
    y = vm["main"](tvm.nd.array(x), tvm.nd.array(w), tvm.nd.array(b))
    result = y.numpy()
    np.testing.assert_array_equal(result, np.maximum(x @ w + b, 0))
    print("bias", b.tolist())
    print(result)


if __name__ == "__main__":
    target = "llvm -num-cores=1"
    info = tvm.support.libinfo()
    print("TVM", tvm.__version__, info["GIT_COMMIT_HASH"])
    print("LLVM", info["LLVM_VERSION"], target)

    print("\n[1] AffineRelu")
    print(AffineRelu.script())
    optimized = relax.get_pipeline("zero")(AffineRelu)
    print("\n[2] after zero")
    print(optimized.script())

    with tvm.transform.PassContext(instruments=[ShowRewrite()]):
        executable = tvm.compile(optimized, target=target)
    print("\n[4] VM after zero + build")
    print(executable.as_text().rstrip())
    vm = relax.VirtualMachine(executable, tvm.cpu())

    x = np.array([[1, -2, 3], [0, 1, -1]], dtype="float32")
    w = np.array([[1, 0], [2, -1], [1, 2]], dtype="float32")
    b = np.array([0.5, -0.5], dtype="float32")
    changed = np.array([0.5, 4.0], dtype="float32")
    run(vm, x, w, b)
    run(vm, x, w, changed)

    direct = tvm.compile(AffineRelu, target=target)
    print("\n[5] VM after direct build")
    print(direct.as_text().rstrip())
    other_vm = relax.VirtualMachine(direct, tvm.cpu())
    run(other_vm, x, w, b)
    run(other_vm, x, w, changed)
