"""Inspect the FX importer and a separate symbolic Relax model. TVM v0.20.0."""
import numpy as np
import torch
import tvm
from tvm import relax
from tvm.relax.frontend.torch import from_fx
from tvm.script import ir as I, relax as R

TARGET = "llvm -num-cores=1"
X = np.array([[1, -2, 3], [0, 1, -1]], "float32")
W = np.array([[1, 0], [2, -1], [1, 2]], "float32")
B = np.array([0.5, -0.5], "float32")


class Model(torch.nn.Module):
    def forward(self, x, weight, bias):
        return torch.relu(x @ weight + bias)


class Stored(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.from_numpy(W.copy()))
        self.bias = torch.nn.Parameter(torch.from_numpy(B.copy()))

    def forward(self, x):
        return torch.relu(x @ self.weight + self.bias)


@I.ir_module
class DynamicAffine:
    @R.function
    def main(x: R.Tensor(("batch", 3), "float32"),
             weight: R.Tensor((3, 2), "float32"),
             bias: R.Tensor((2,), "float32")) -> R.Tensor(("batch", 2), "float32"):
        with R.dataflow():
            mm = R.matmul(x, weight)
            added = R.add(mm, bias)
            y = R.nn.relu(added)
            R.output(y)
        return y


def build(mod):
    executable = tvm.compile(relax.get_pipeline("zero")(mod), target=TARGET)
    return relax.VirtualMachine(executable, tvm.cpu())


def check(vm, x, args):
    y = vm["main"](tvm.nd.array(x), *map(tvm.nd.array, args)).numpy()
    np.testing.assert_array_equal(y, np.maximum(x @ W + B, 0))
    print("rows", len(x), "output", y.shape, "bytes", y.nbytes, "first row", y[0].tolist())


if __name__ == "__main__":
    print("TVM", tvm.__version__, "torch", torch.__version__, TARGET)
    fx = torch.fx.symbolic_trace(Model())
    print("\n[1] FX")
    print(fx.graph)
    spec = [((2, 3), "float32"), ((3, 2), "float32"), ((2,), "float32")]
    two = from_fx(fx, spec)
    print("\n[2] Static Relax")
    print(two.script())
    for binding in two["main"].body.blocks[0].bindings:
        v = binding.var
        print(v.name_hint, type(v).__name__, type(v.struct_info).__name__,
              v.struct_info.ndim, v.struct_info.dtype)

    print("\n[3] Same FX graph, different input_info")
    x5 = np.arange(15, dtype="float32").reshape(5, 3)
    five = from_fx(fx, [((5, 3), "float32"), *spec[1:]])
    print(five.script())
    vm2 = build(two)
    check(vm2, X, (W, B))
    check(build(five), x5, (W, B))
    try:
        check(vm2, x5, (W, B))
    except (ValueError, RuntimeError, tvm.error.TVMError) as err:
        assert "shape[0]" in str(err)
        print("calling the two-row VM with five rows:", str(err).splitlines()[-1])
    else:
        raise AssertionError("unexpectedly accepted five rows")
    single = from_fx(fx, [*spec[:2], ((1,), "float32")])
    b1 = B[:1]
    args = [tvm.nd.array(v) for v in (X, W, b1)]
    y = build(single)["main"](*args).numpy()
    np.testing.assert_array_equal(y, np.maximum(X @ W + b1, 0))
    print("length-one bias after reimport:", y.tolist())
    try:
        vm2["main"](*args)
    except (ValueError, RuntimeError, tvm.error.TVMError) as err:
        assert "shape[0]" in str(err)
        print("same bias in the original VM:", str(err).splitlines()[-1])
    else:
        raise AssertionError("unexpectedly accepted length one")
    try:
        from_fx(fx, [*spec[:2], ((3,), "float32")])
    except (ValueError, tvm.error.TVMError) as err:
        assert "broadcast" in str(err).lower()
        print("importing a length-three bias:", str(err).splitlines()[-1])
    else:
        raise AssertionError("unexpectedly accepted incompatible broadcast")

    print("\n[4] Parameters stored on the module")
    stored = torch.fx.symbolic_trace(Stored())
    print(stored.graph)
    bound = from_fx(stored, spec[:1])
    exposed = from_fx(stored, spec[:1], keep_params_as_input=True)
    for module in (bound, exposed):
        print("main arguments:", [p.name_hint for p in module["main"].params])
        print(module.script())
    check(build(bound), X, ())
    detached, params = relax.frontend.detach_params(exposed)
    check(build(detached), X, [p.numpy() for p in params["main"]])

    print("\n[5] Handwritten symbolic Relax")
    print(DynamicAffine.script())
    print(relax.get_pipeline("zero")(DynamicAffine).script())
    dynamic = build(DynamicAffine)
    for a in (X[:1], X, x5):
        check(dynamic, a, (W, B))
