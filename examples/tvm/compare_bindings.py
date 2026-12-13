"""Compare two small programs in a fresh process with TVM v0.20.0 and LLVM."""
import numpy as np
import tvm
from tvm import relax
from tvm.script import ir as I, relax as R


@I.ir_module
class Inside:
    @R.function
    def main(x: R.Tensor((256,), "float32")):
        with R.dataflow():
            y = R.reshape(x, (64, 4))
            z = R.add(y, y)
            R.output(z)
        return z


@I.ir_module
class Ordinary:
    @R.function
    def main(x: R.Tensor((256,), "float32")):
        y = R.reshape(x, (64, 4))
        z = R.add(y, y)
        return z


@tvm.instrument.pass_instrument
class Changes:
    def __init__(self):
        self.last = None

    def run_after_pass(self, mod, info):
        if "main" not in mod or not isinstance(mod["main"], relax.Function):
            return
        text = mod["main"].script()
        if info.name == "RewriteDataflowReshape":
            print("RewriteDataflowReshape changed main text:", text != self.last)
        if text != self.last:
            print("After", info.name, "functions:",
                  sorted(v.name_hint for v in mod.get_global_vars()))
            print(text)
            self.last = text


def address(array):
    t = array.handle.contents
    return t.data + t.byte_offset


def observe(model):
    print("\n==", model.__name__, "==")
    print(model.script())
    with tvm.transform.PassContext(instruments=[Changes()]):
        exe = tvm.compile(model, target="llvm -num-cores=1")
    print(exe.as_text())
    vm = relax.VirtualMachine(exe, tvm.cpu())
    values = np.arange(256, dtype="float32")
    x = tvm.nd.array(values)

    add_addresses = []

    def log(_fn, name, before, _result, *args):
        if before:
            print("call", name)
            if str(name) == "add":
                add_addresses.extend(address(a) for a in args)
                print("arguments at x's address:", [p == address(x) for p in add_addresses])
                print("first two add inputs start together:", add_addresses[0] == add_addresses[1])

    vm.set_instrument(log)
    out = vm["main"](x)
    np.testing.assert_array_equal(out.numpy(), 2 * values.reshape(64, 4))
    assert len(add_addresses) == 3 and add_addresses[2] == address(out)
    print("third add argument starts at returned tensor:", add_addresses[2] == address(out))
    print("output starts at x:", address(out) == address(x), "last value:", out.numpy()[-1, -1])


if __name__ == "__main__":
    print("TVM", tvm.__version__, tvm.support.libinfo()["GIT_COMMIT_HASH"])
    for mod in (Inside, Ordinary):
        observe(mod)
