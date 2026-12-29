"""Load in a second process with TVM_USE_RUNTIME_LIB=1."""
from pathlib import Path
import sys

import numpy as np
import tvm
from tvm.runtime.relax_vm import VirtualMachine

NAMES = ["matmul", "add", "relu"]


def tensor(values):
    return tvm.nd.array(np.asarray(values, dtype="float32"))


def direct(mod, x, w, bias):
    # This driver knows these exact shapes and argument orders.
    c, z, y = (tvm.nd.empty((2, 2), "float32") for _ in range(3))
    mm, add, relu = [mod.get_function(name, query_imports=True) for name in NAMES]
    mm(x, w, c)
    add(c, bias, z)
    relu(z, y)
    return c, y


def execute(folder, pair, mode):
    tag = ("pair" if pair else "one") + "-" + mode
    mod = tvm.runtime.load_module(str((folder / (tag + ".so")).resolve()))
    vm = VirtualMachine(mod, tvm.cpu())
    x = tensor([[1, -2, 3], [4, 0, -1]])
    w = tensor([[2, 0], [1, 5], [1, -2]])
    events = []

    def hook(fn, name, before, result, *args):
        if before:
            events.append(str(name))

    vm.set_instrument(hook)
    print(tag)
    try:
        vm["main"](x, w, tensor([1, 2, 3]))
    except tvm.error.TVMError as exc:
        if not ("shape[0] mismatch" in str(exc) and "param=b" in str(exc)):
            raise
    else:
        raise AssertionError("accepted a wrong bias length")
    print("bad bias rejected, observed calls:", *events)
    assert not set(NAMES).intersection(events)

    for b in ([1, 2], [-9, 19]):
        bias = tensor(b)
        events.clear()
        result = vm["main"](x, w, bias)
        if mode == "bytecode":
            assert [n for n in events if n in NAMES] == NAMES
            assert ("vm.builtin.make_tuple" in events) == pair
        else:
            assert events == []
        print("VM before-call events:", *events)
        # The same exported functions are also callable by a hand-written host.
        c, y = direct(mod, x, w, bias)
        expected = np.asarray([[3, -16], [7, 2]], dtype="float32")
        want_y = np.maximum(expected + np.array(b, dtype="float32"), 0)
        np.testing.assert_array_equal(c.numpy(), expected)
        np.testing.assert_array_equal(y.numpy(), want_y)
        if pair:
            assert len(result) == 2
            np.testing.assert_array_equal(result[0].numpy(), expected)
        np.testing.assert_array_equal((result[1] if pair else result).numpy(), want_y)
        print("direct and VM OK, b", b, "Y", y.numpy().tolist())


if __name__ == "__main__":
    print(tvm.__version__, tvm._ffi.base._LIB_NAME)
    if not tvm._ffi.base._RUNTIME_ONLY:
        raise SystemExit("start a new process with TVM_USE_RUNTIME_LIB=1")
    for both in (False, True):
        for kind in ("bytecode", "compiled"):
            execute(Path(sys.argv[1]), both, kind)
