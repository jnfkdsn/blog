"""Hold two Inductor programs fixed. Vary only capture boundaries."""
import json

import torch

from cuts import split, residual
from probe import trace, save, root


@torch.no_grad()
def main():
    torch.manual_seed(363)
    stream = torch.cuda.Stream()
    torch.cuda.set_stream(stream)
    args = [torch.randn(32, 2048, device="cuda", dtype=torch.bfloat16) for _ in range(2)]
    args.append(torch.randn(2048, device="cuda"))
    parts, parent = [], []

    def backend(gm, samples):
        m = split(gm, "fixed", parts)
        parent.append(m)
        return m.forward

    fn = torch.compile(residual, dynamic=False, fullgraph=True, backend=backend)
    for _ in range(4):
        fn(*args)
    m, = parent
    assert len(parts) == 2
    # Capture the already initialized split program as one or two graphs.
    together, left, right = (torch.cuda.CUDAGraph() for _ in range(3))
    with torch.cuda.graph(together, stream=stream):
        y, = m(*args)
    with torch.cuda.graph(left, stream=stream):
        r = m.submod_0(*args[:2])
    with torch.cuda.graph(right, stream=stream):
        z = m.submod_1(r,args[-1])

    def single():
        together.replay()

    def double():
        left.replay()
        right.replay()

    single()
    double()
    before = y.clone()
    args[0].neg_()
    expected = fn(*args)
    assert not torch.equal(before,expected)
    report = {}
    for tag, call, dest, launches in [("joined",single,y,1),("separate",double,z,2)]:
        dest.fill_(torch.nan)
        _, kernels = trace(tag,call)
        assert torch.equal(dest,expected)
        events = json.loads((root/(tag+".trace")).read_text())["traceEvents"]
        submits = [evt["name"] for evt in events if evt.get("cat")=="cuda_runtime"
                   and evt["name"].startswith("cudaGraphLaunch")]
        print(tag,submits,[k["name"] for k in kernels])
        assert len(submits)==launches
        report[tag] = dict(submits=submits,kernels=kernels,equal=True)
    assert len(parts)==2 and len(parent)==1
    save("replay",dict(deliveries=len(parent),compiled=len(parts),runs=report))


if __name__ == "__main__":
    main()
