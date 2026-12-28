"""Send the same real endpoint to Inductor. This is not a latency measurement."""
import torch
import os
import argparse
from pathlib import Path
from qwen import collect, Tail, Qwen3ForCausalLM, Tokenizer, first
from observe import save, compare
from unittest.mock import patch


@torch.no_grad()
def main(keep_casts):
    if torch.cuda.mem_get_info()[0] < 5 << 30:
        raise RuntimeError("allow 5 GiB of free CUDA memory")
    root = Path(os.environ["Q3"])
    net = Qwen3ForCausalLM.from_pretrained(root, local_files_only=True, dtype=torch.bfloat16,
                                          attn_implementation="sdpa").eval().cuda()
    tails, _, gold, schedule = collect(net, Tokenizer.from_file(str(root/"tokenizer.json")))
    torch._inductor.config.triton.cudagraphs = False
    torch._inductor.config.emulate_precision_casts = keep_casts
    submissions, launches = [], []

    def backend(gm, examples):
        submissions.append(gm.code.strip())
        number = len(submissions)
        execute = torch._inductor.compile(gm, examples)

        def run(*args):
            launches.append(number)
            return execute(*args)
        return run

    opt = torch.compile(Tail(net).eval(), fullgraph=True, dynamic=False, backend=backend)
    changes = []
    for (x, take), ref in zip(tails, gold, strict=True):
        y = opt(x, take)
        assert y.shape == ref.shape and y.dtype == ref.dtype
        assert torch.isfinite(y).all()
        changes.append([first.distance(a, b) for a, b in zip(y, ref, strict=True)])
    probe = []
    # Diagnostic for this build only: inspect a copy of each argument at the
    # generated wrapper's external mm call. Restore the callable on leaving.
    from torch._inductor.select_algorithm import extern_kernels
    original = extern_kernels.mm
    captured = []

    def tap(lhs, rhs, **kw):
        captured.append((lhs.clone(), rhs.data_ptr(), list(rhs.stride())))
        return original(lhs, rhs, **kw)

    for (x, take), ref in zip(tails, gold, strict=True):
        captured.clear()
        with patch.object(extern_kernels, "mm", tap):
            compiled = opt(x, take)
        item = dict(shape=list(compiled.shape), stride=list(compiled.stride()),
                    storage=compiled.untyped_storage().nbytes(), observed_mm=len(captured))
        probe.append(item)
        if len(captured) != 1:
            continue
        padded, addr, stride = captured[0]
        right = net.lm_head.weight.t()
        if addr != right.data_ptr() or stride != list(right.stride()) or padded.shape != (8, 2048):
            continue
        eager = net.model.norm(x.index_select(0, take))
        item["rows"] = len(padded)
        item["others_nonzero"] = padded[2:].count_nonzero().item()
        item["norm"] = compare(padded[:2], eager)
        inp = x.index_select(0, take).float()
        gain = net.model.norm.weight
        u = inp * torch.rsqrt(inp.pow(2).mean(-1, keepdim=True) + net.model.norm.variance_epsilon)
        early = u.to(x.dtype) * gain
        late = (u * gain.float()).to(x.dtype)
        assert torch.equal(early, eager)
        item["late"] = compare(padded[:2], late)
        item["rounding"] = compare(early, late)
        distinct = (early != late).nonzero()
        if len(distinct):
            i, j = distinct[0].tolist()
            item["example"] = dict(row=i, col=j, normalized=float(u[i,j]), gain=float(gain[j]),
                                   early=float(early[i,j]), late=float(late[i,j]),
                                   actual=float(padded[i,j]))
        item["test"] = {}
        for source, lhs in [("ordinary", eager), ("captured", padded[:2])]:
            for m in (2, 8):
                a = lhs if m == 2 else torch.cat((lhs, padded[2:]))
                out = torch.empty((m, right.size(1)), dtype=lhs.dtype, device=lhs.device)
                torch.mm(a, right, out=out)
                item["test"][source+str(m)] = dict(vs_ref=compare(out[:2], ref),
                                                   vs_compiled=compare(out[:2], compiled))
    print("probe", probe)
    print("FX", len(submissions), "call", launches, "versus original", changes)
    save("keep" if keep_casts else "bridge",
         dict(keep_casts=keep_casts, schedule=schedule, gpu=torch.cuda.get_device_name(),
                        fx=submissions, runs=launches, changes=changes, probe=probe))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--keep-casts", action="store_true")
    main(p.parse_args().keep_casts)
