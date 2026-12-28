"""Collect actual mm candidates. The last cases are in-process diagnostic interventions."""
import importlib
from contextlib import nullcontext
from unittest.mock import patch

import torch
from torch._inductor import config, utils
from probe import lower, trace, save


def project(x, weight):
    return x @ weight.t()


def try_mm(name, x, w, backends, control):
    mm = importlib.import_module("torch._inductor.kernel.mm")
    original = mm.autotune_select_algorithm
    offered, parts = [], []

    def record(op, choices, *args, **kw):
        if op == "mm":
            offered.append([dict(kind=type(c).__name__, name=c.name) for c in choices])
        return original(op, choices, *args, **kw)

    torch.compiler.reset()
    # This diagnostic changes one template eligibility decision for this compilation.
    # It does not change reported hardware limits or persist edits to PyTorch.
    gate = patch.object(utils, "is_big_gpu", return_value=True) if control else nullcontext()
    with gate, patch.object(mm, "autotune_select_algorithm", record), config.patch(
        {"max_autotune_gemm": True, "max_autotune_gemm_backends": backends}):
        fn = torch.compile(project, backend=lambda gm,args:lower(gm,args,name,parts),
                           dynamic=False,fullgraph=True)
        y = fn(x,w)
        z, kernels = trace(name,lambda:fn(x,w))
    assert torch.equal(y,z)
    ref = x.float() @ w.float().t()
    delta = (y.float()-ref).abs()
    assert torch.isfinite(y).all()
    assert delta.max().item() < .05
    assert offered
    print(name,[len(s) for s in offered],[a["name"] for a in kernels])
    return dict(backends=backends, intervention=control, offered=offered, parts=parts,
                kernels=kernels, max_abs=delta.max().item(), mean_abs=delta.mean().item())


@torch.no_grad()
def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(87)
    x = torch.randn(128,2048,device="cuda",dtype=torch.bfloat16)
    w = (torch.randn(1536,2048,device="cuda") / 2048**.5).bfloat16()
    data = dict(is_big=utils.is_big_gpu(x.device))
    for name,backends,force in [("stock","ATEN,TRITON",False),("mixed","ATEN,TRITON",True),
                                ("template","TRITON",True)]:
        data[name] = try_mm(name,x,w,backends,force)
    save("choices",data)


if __name__=="__main__":
    main()
