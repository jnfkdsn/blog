"""Same FX graph, different legal partitions. No JIT on the profiled calls."""
import operator

import torch
from torch.fx.passes.split_module import split_module
from probe import lower, trace, save


def residual(x, skip, gain):
    r = x.float() + skip.float()
    inv = torch.rsqrt(r.square().mean(-1, keepdim=True) + 1e-6)
    return (r * inv * gain).bfloat16()


def expose(x, skip, gain):
    r = x.float() + skip.float()
    inv = torch.rsqrt(r.square().mean(-1, keepdim=True) + 1e-6)
    return (r * inv * gain).bfloat16(), r


class Part(torch.nn.Module):
    def __init__(self, gm, name, log):
        super().__init__()
        self.gm, self.name, self.log = gm, name, log
        self.execute = None

    def forward(self, *args):
        if self.execute is None:
            self.execute = lower(self.gm, args, self.name, self.log)
        return self.execute(*args)


def split(gm, name, log):
    # Number nodes in source order, with r in part 0 and its users in part 1.
    parts = {}
    group = 0
    for node in gm.graph.nodes:
        parts[node] = group
        if node.op == "call_function" and node.target is operator.add and isinstance(node.args[1], torch.fx.Node):
            group = 1
    m = split_module(gm, None, parts.__getitem__, keep_original_order=True)
    children = list(m.named_children())
    assert len(children) == 2
    for key, child in children:
        setattr(m, key, Part(child, name+"-"+key, log))
    return m


@torch.no_grad()
def main():
    torch.manual_seed(363)
    args = [torch.randn(32, 2048, device="cuda", dtype=torch.bfloat16) for _ in range(2)]
    args.append(torch.randn(2048, device="cuda"))
    y, r = expose(*args)
    report, prior = {}, None
    for name in ("whole", "split", "expose"):
        torch.compiler.reset()
        audit = dict(parts=[], deliveries=0)
        report[name] = audit

        def backend(gm, samples):
            audit["deliveries"] += 1
            audit["input"] = gm.code.strip()
            if name != "split":
                return lower(gm, samples, name, audit["parts"])
            module = split(gm, name, audit["parts"])
            audit["orchestration"] = module.code.strip()
            return module.forward

        fn = torch.compile(expose if name == "expose" else residual,
                           dynamic=False, fullgraph=True, backend=backend)
        fn(*args)
        result, audit["kernels"] = trace(name, lambda: fn(*args))
        if name == "expose":
            result, stored = result
            assert torch.equal(stored, r)
        assert audit["deliveries"] == 1
        if prior is None:
            prior = result
        audit["vs_whole"] = int((result != prior).sum())
        audit["max_abs"] = (result.float()-y.float()).abs().max().item()
        torch.testing.assert_close(result, y, rtol=.02, atol=.001)
        print(name, audit["max_abs"], [k["name"] for k in audit["kernels"]])
    assert report["split"]["input"] == report["whole"]["input"]
    save("cuts", report)


if __name__ == "__main__":
    main()
