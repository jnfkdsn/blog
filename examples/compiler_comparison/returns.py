"""Trace the same three CPU functions through Inductor or TVM v0.20.0.

TORCHINDUCTOR_FORCE_DISABLE_CACHES=1 TORCH_LOGS=aot_graphs,post_grad_graphs,ir_post_fusion,output_code python returns.py
python returns.py --tvm
"""
import argparse
import re

import torch


def single(x, w, b):
    return torch.relu(x @ w + b)


def with_bias(x, w, b):
    t = x @ w + b
    return t, torch.relu(t)


def with_product(x, w, b):
    m = x @ w
    return m, torch.relu(m + b)


def run_tvm(fn, inputs):
    import tvm
    from tvm import relax
    from tvm.relax.frontend.torch import from_fx

    target = "llvm -num-cores=1"
    print(f"\n# {fn.__name__} | TVM {tvm.__version__}, {target}, "
          f"LLVM {tvm.support.libinfo()['LLVM_VERSION']}")
    gm = torch.fx.symbolic_trace(fn)
    print(gm.code.strip())
    mod = from_fx(gm, [(tuple(x.shape), "float32") for x in inputs])
    print(mod.script())
    if fn is single:
        print("\n# Control: direct tvm.compile, no extra Relax passes")
        direct = tvm.compile(mod, target=target)
        print(direct.as_text().rstrip())
        vm = relax.VirtualMachine(direct, tvm.cpu())
        y = vm["main"](*(tvm.nd.array(x.numpy()) for x in inputs))
        torch.testing.assert_close(torch.from_numpy(y.numpy()), fn(*inputs), rtol=0, atol=0)
    print("\n# Compile after the five explicit Relax passes below")
    for transform in (
        relax.transform.LegalizeOps(),
        relax.transform.AnnotateTIROpPattern(),
        relax.transform.FoldConstant(),
        relax.transform.FuseOps(),
        relax.transform.FuseTIR(),
    ):
        mod = transform(mod)
        stage = transform.info.name
        print("\n#", stage)
        if stage.endswith(("FuseOps", "FuseTIR")):
            print(mod.script())
        elif stage.endswith("LegalizeOps"):
            print(mod["main"].script())

    exe = tvm.compile(mod, target=target)
    print("\n# VM")
    print(exe.as_text().rstrip())
    # Function names and vectorization depend on the build. Keep just the
    # numerical functions here. The packed calling convention adds other code.
    for lib in exe.mod.imported_modules:
        if lib.type_key == "llvm":
            code = lib.get_source("ll")
            for body in re.findall(r"^define [^\n]*_compute_\(.*?^}", code, re.M | re.S):
                print("\n# LLVM (debug intrinsics omitted)")
                print("\n".join(line for line in body.splitlines() if "@llvm.dbg." not in line))

    vm = relax.VirtualMachine(exe, tvm.cpu())
    result = vm["main"](*(tvm.nd.array(x.numpy()) for x in inputs))
    if fn is with_bias:
        check_writes(fn, inputs, lambda *xs: vm["main"](*(tvm.nd.array(x.numpy()) for x in xs)))
    if isinstance(result, tvm.nd.NDArray):
        return torch.from_numpy(result.numpy())
    return tuple(torch.from_numpy(x.numpy()) for x in result)


def check_writes(fn, inputs, run):
    """Keep the original VM arrays or tensors alive for the write test."""
    x, w, b = inputs
    new_bias = b.clone()
    new_bias[1] = 3.
    t, y = run(x, w, new_bias)
    torch.testing.assert_close(t.numpy(), y.numpy(), rtol=0, atol=0)
    if isinstance(t, torch.Tensor):
        t[1, 1] = 99
    else:
        data = t.numpy()
        data[1, 1] = 99
        t.copyfrom(data)
    print("equal outputs, after write:", t.numpy()[1, 1], y.numpy()[1, 1])
    assert t.numpy()[1, 1] == 99 and y.numpy()[1, 1] == 0
    restored = run(x, w, b)
    for actual, expected in zip(restored, fn(*inputs)):
        torch.testing.assert_close(actual.numpy(), expected.numpy(), rtol=0, atol=0)
    print("restored bias:", *(z.numpy()[1, 1] for z in restored))


@torch.no_grad()
def main(use_tvm):
    torch.set_num_threads(1)
    x = torch.tensor([[1., -2., 3.], [0., 1., -1.]])
    w = torch.tensor([[1., 0.], [2., -1.], [1., 2.]])
    b = torch.tensor([.5, -.5])
    print("torch", torch.__version__, x.device)
    for fn in (single, with_bias, with_product):
        if use_tvm:
            result = run_tvm(fn, (x, w, b))
        else:
            run = torch.compile(fn, backend="inductor", fullgraph=True, dynamic=False)
            result = run(x, w, b)
            if fn is with_bias:
                check_writes(fn, (x, w, b), run)
        torch.testing.assert_close(result, fn(x, w, b), rtol=0, atol=0)
        outputs = result if isinstance(result, tuple) else (result,)
        print(fn.__name__, *(v.tolist() for v in outputs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tvm", action="store_true", help="import all three FX graphs into TVM")
    main(parser.parse_args().tvm)
