"""Observe CPU output aliasing. Tested with torch 2.7.1+cpu and optional TVM v0.20.0."""
import argparse
import torch


def pair(x):
    a = torch.relu(x)
    return a, torch.relu(a)


def candidate(x):
    # Deliberately fails the independent-output requirement of pair.
    a = torch.relu(x)
    return a, a


def copied(x):
    a = torch.relu(x)
    return a, a.clone()


def single(x):
    return torch.relu(torch.relu(x))


def read_fx(fn, x):
    """Capture exactly these two test functions. The backend executes FX Python."""
    events = []

    def backend(gm, _):
        inner, outer = [n for n in gm.graph.nodes
                        if n.op == "call_function" and n.target is torch.relu]
        assert outer.args == (inner,) and not inner.kwargs and not outer.kwargs
        users = [u.op for u in inner.users]
        if len(users) == 1:
            outer.replace_all_uses_with(inner)
            gm.graph.erase_node(outer)
            gm.graph.lint()
            gm.recompile()
        events.append(users)
        return gm.forward

    run = torch.compile(fn, backend=backend, fullgraph=True, dynamic=False)
    actual = run(x)
    torch.testing.assert_close(actual, fn(x), rtol=0, atol=0)
    assert len(events) == 1
    print("FX", fn.__name__, "inner users:", events[0])
    return actual, events[0]


def observe_torch(inductor):
    torch.set_num_threads(1)
    x = torch.tensor([-2., 0., 3., 8.], dtype=torch.float32)
    print("PyTorch", torch.__version__, x.device)
    with torch.no_grad():
        original = pair(x)
        changed = candidate(x)
        torch.testing.assert_close(changed, original, rtol=0, atol=0)
        guarded, users = read_fx(pair, x)
        assert sorted(users) == ["call_function", "output"]
        _, users = read_fx(single, x)
        assert users == ["call_function"]
        for name, (a, b), expected in [
            ("pair", original, 0), ("candidate", changed, 99),
            ("guarded", guarded, 0), ("copied", copied(x), 0)
        ]:
            print(name, "before", a.tolist(), b.tolist())
            a[0] = 99
            print(name, "after ", a.tolist(), b.tolist())
            assert a[0] == 99 and b[0] == expected
        if inductor:
            run = torch.compile(copied, backend="inductor", fullgraph=True, dynamic=False)
            a, b = run(x)
            torch.testing.assert_close((a, b), copied(x), rtol=0, atol=0)
            a[0] = 99
            print("Inductor copied after", a.tolist(), b.tolist())
            assert a[0] == 99 and b[0] == 0


def observe_relax():
    import numpy as np
    import tvm
    from tvm import relax
    from tvm.relax.dpl import is_op, rewrite_call, wildcard
    from tvm.script import ir as I, relax as R

    @I.ir_module
    class Original:
        @R.function
        def main(x: R.Tensor((4,), "float32")):
            with R.dataflow():
                a = R.nn.relu(x)
                b = R.nn.relu(a)
                R.output(a, b)
            return a, b

    inner = is_op("relax.nn.relu")(wildcard())
    outer = is_op("relax.nn.relu")(inner)
    new_main = rewrite_call(outer, lambda call, matched: matched[inner], Original["main"])
    rewritten = tvm.IRModule({"main": new_main})
    print("TVM", tvm.__version__, "LLVM CPU")
    for label, mod, calls in [("original", Original, 2), ("rewritten", rewritten, 1)]:
        script = mod["main"].script()
        print(script)
        assert script.count("R.nn.relu(") == calls
        lowered = relax.get_pipeline("zero")(mod)
        exe = tvm.compile(lowered, target="llvm -num-cores=1")
        vm = relax.VirtualMachine(exe, tvm.cpu())
        x = np.array([-2., 0., 3., 8.], dtype="float32")
        a, b = vm["main"](tvm.nd.array(x))
        for array in (a, b):
            np.testing.assert_array_equal(array.numpy(), np.maximum(x, 0))
        print(label, "before", a.numpy().tolist(), b.numpy().tolist())
        # Write into the VM result itself. Editing the NumPy copy alone has no effect.
        data = a.numpy()
        data[0] = 99
        a.copyfrom(data)
        print(label, "after ", a.numpy().tolist(), b.numpy().tolist())
        assert a.numpy()[0] == 99
        # Sharing is an observation of this runtime, not a Relax value guarantee.

    # A separate import test. No rewrite_call here.
    from tvm.relax.frontend.torch import from_fx
    gm = torch.fx.symbolic_trace(copied)
    print("\n# clone in FX")
    print(gm.code.strip())
    imported = from_fx(gm, [((4,), "float32")])
    print(imported.script())
    exe = tvm.compile(relax.get_pipeline("zero")(imported), target="llvm -num-cores=1")
    print(exe.as_text().rstrip())
    vm = relax.VirtualMachine(exe, tvm.cpu())
    for copy_at_exit in (False, True):
        a, b = vm["main"](tvm.nd.array(x))
        if copy_at_exit:
            b = b.copyto(tvm.cpu())
        for array in (a, b):
            np.testing.assert_array_equal(array.numpy(), np.maximum(x, 0))
        data = a.numpy()
        data[0] = 99
        a.copyfrom(data)
        print("copy_at_exit", copy_at_exit, "after", a.numpy().tolist(), b.numpy().tolist())
        assert a.numpy()[0] == 99
        if copy_at_exit:
            assert b.numpy()[0] == 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--relax", action="store_true", help="also run TVM v0.20.0 with LLVM")
    parser.add_argument("--inductor", action="store_true", help="also compile copied with Inductor")
    args = parser.parse_args()
    observe_torch(args.inductor)
    if args.relax:
        observe_relax()
