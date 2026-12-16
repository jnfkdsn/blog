"""TORCH_LOGS=recompiles python batches.py [--tvm]. Keep x, w and b separate."""
import argparse
import torch

from returns import single


def cases(k, n):
    def matrix(m, n):
        return torch.arange(m * n, dtype=torch.float32).reshape(m, n) - 2

    w = matrix(k, n)
    b = torch.arange(n, dtype=torch.float32) - .5
    for batch in (2, 5, 2):
        yield matrix(batch, k), w, b


def count_graphs(k, n, dynamic):
    torch._dynamo.reset()
    graphs = []

    def backend(gm, example_inputs):
        graphs.append(gm)
        return gm.forward

    run = torch.compile(single, backend=backend, fullgraph=True, dynamic=dynamic)
    counts = []
    for xs in cases(k, n):
        torch.testing.assert_close(run(*xs), single(*xs), rtol=0, atol=0)
        counts.append(len(graphs))
    print(f"Dynamo K={k} N={n} dynamic={dynamic} graphs:", counts)


def try_vm(symbolic, dump_llvm):
    import tvm
    from tvm import relax
    from tvm.relax.frontend.torch import from_fx

    batch = tvm.tir.Var("B", "int64") if symbolic else 2
    specs = [((batch, 3), "float32"), ((3, 2), "float32"), ((2,), "float32")]
    mod = from_fx(torch.fx.symbolic_trace(single), specs)
    print("TVM", tvm.__version__, "symbolic =", symbolic)
    print(mod["main"].script())
    mod = relax.get_pipeline("zero")(mod)
    exe = tvm.compile(mod, target="llvm -num-cores=1")
    print("\n".join(line for line in exe.as_text().splitlines()
                    if "call" in line and "vm.builtin" not in line))
    if dump_llvm:
        for lib in exe.mod.imported_modules:
            if lib.type_key == "llvm":
                print(lib.get_source("ll"))
    vm = relax.VirtualMachine(exe, tvm.cpu())
    for xs in cases(3, 2):
        rows = xs[0].shape[0]
        try:
            out = vm["main"](*(tvm.nd.array(x.numpy()) for x in xs))
        except (ValueError, tvm.error.TVMError) as error:
            if symbolic or rows == 2 or "shape" not in str(error).lower():
                raise
            print("B =", rows, str(error).strip().splitlines()[-1])
            continue
        assert symbolic or rows == 2
        torch.testing.assert_close(torch.from_numpy(out.numpy()), single(*xs), rtol=0, atol=0)
        print("B =", rows, "OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tvm", action="store_true", help="also test two TVM v0.20.0 VMs")
    parser.add_argument("--llvm", action="store_true", help="include TVM and print the full LLVM IR")
    args = parser.parse_args()
    with torch.no_grad():
        print("torch", torch.__version__, "CPU, B = 2, 5, 2")
        for shape in ((3, 2), (3, 4), (7, 3)):
            for dynamic in (False, True):
                count_graphs(*shape, dynamic)
        if args.tvm or args.llvm:
            try_vm(False, args.llvm)
            try_vm(True, args.llvm)
