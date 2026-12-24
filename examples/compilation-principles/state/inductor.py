"""Optional CPU trace. PyTorch 2.7.1+cpu, internal hooks specific to this build."""
from pathlib import Path
import sys
from unittest.mock import patch

import torch
from torch._inductor.graph import GraphLowering

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "schedules"))
from matrix import example


def layer(x, w, b):
    t = x @ w + b
    return t - t.amax(dim=1, keepdim=True), t


def main():
    x, w, b = [torch.tensor(a, dtype=torch.float32) for a in example()]
    addr = w.data_ptr()
    graphs, sources = [], []

    def compile_and_keep(gm, args):
        graphs.append(gm.code)
        return torch._inductor.compile(gm, args)

    run = torch.compile(layer, backend=compile_and_keep, fullgraph=True, dynamic=False)
    print(torch.__version__, torch.version.git_version, "CPU FP32")
    with patch.object(GraphLowering, "save_output_code", sources.append):
        y0, t0 = run(x, w, b)
        old = y0.clone(), t0.clone()
        w[0, 0] += 1
        y1, t1 = run(x, w, b)
    expected = layer(x, w, b)
    assert w.data_ptr() == addr
    for actual, ref in zip((y0, t0, y1, t1), old + expected):
        torch.testing.assert_close(actual, ref, rtol=0, atol=0)
    original = w.clone()
    original[0, 0] -= 1
    torch.testing.assert_close(old, layer(x, original, b), rtol=0, atol=0)
    assert len(graphs) == len(sources) == 1, "check the pinned build and disable caches"
    print("graphs", len(graphs), "sources", len(sources), "same w address", True)
    for line in sources[0].splitlines():
        if line.startswith(("    extern_kernels.", "    cpp_fused_", "    return (buf")):
            print(line)
    for name, y, t in (("old after second call", y0, t0), ("new", y1, t1)):
        print(name, "t00 max0 y00", t[0, 0].item(), t[0].max().item(), y[0, 0].item())


if __name__ == "__main__":
    main()
