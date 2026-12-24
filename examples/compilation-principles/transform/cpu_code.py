"""PyTorch 2.7.1 CPU. Capture generated source for inspection, not performance."""
from pathlib import Path
import re
from unittest.mock import patch

import torch
from torch._inductor.graph import GraphLowering
from fx_shift import single, pair


def inspect(fn, x, b, directory):
    torch._dynamo.reset()
    saved = []
    compiled = torch.compile(fn, backend="inductor", fullgraph=True, dynamic=False)
    with patch.object(GraphLowering, "save_output_code", saved.append):
        value = compiled(x, b)
    expected = fn(x, b)
    torch.testing.assert_close(value, expected, atol=0, rtol=0)
    if fn is pair:
        value[0][0, 0] += 1
        assert torch.equal(value[1], expected[1])
        first = value[0].clone()
        value[1][0, 0] += 1
        assert torch.equal(value[0], first)
    if len(saved) != 1:
        raise RuntimeError("Expected one source listing. Check the version and disable caches.")
    source = re.sub(r'#include "[^"\n]+\.h"', '#include "<temporary-header>.h"', saved[0])
    (directory / f"{fn.__name__}.cpu.txt").write_text(source, encoding="utf-8")
    for line in source.splitlines():
        if line.startswith(("    cpp_fused_", "    return (buf")):
            print(fn.__name__, line.strip())


if __name__ == "__main__":
    print(torch.__version__, torch.version.git_version, "CPU")
    torch.set_num_threads(1)
    out = Path("runs")
    out.mkdir(exist_ok=True)
    scores = torch.arange(51, dtype=torch.float32).reshape(3, 17) % 13 - 6
    bias = torch.arange(17, dtype=torch.float32) * 3 % 11 - 5
    for program in (single, pair):
        inspect(program, scores, bias, out)
