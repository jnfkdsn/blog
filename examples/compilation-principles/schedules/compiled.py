"""PyTorch 2.7.1+cpu. Compare a library call, generated loops and return requirements."""
from pathlib import Path
import re
import sys
from unittest.mock import patch

import torch
from torch._inductor.graph import GraphLowering

from matrix import example, reference

# Use exactly the two chapter 9 functions, now with an externally computed X.
transform = Path(__file__).resolve().parents[1] / "transform"
sys.path.insert(0, str(transform))
from fx_shift import single, pair


def one(a, w, b):
    t = a @ w + b
    return t - t.amax(dim=1, keepdim=True)


def both(a, w, b):
    t = a @ w + b
    return t - t.amax(dim=1, keepdim=True), t


def score_only(a, w, b):
    return a @ w + b


def with_product(a, w, b):
    x = a @ w
    return x, x + b


def inspect(fn, args, expected):
    before = [x.clone() for x in args]
    torch._dynamo.reset()
    sources = []
    run = torch.compile(fn, backend="inductor", fullgraph=True, dynamic=False)
    with patch.object(GraphLowering, "save_output_code", sources.append):
        actual = run(*args)
    if len(sources) != 1:
        raise RuntimeError("Disable Inductor caches and check the PyTorch version")
    source = re.sub(r'#include "[^"\n]+\.h"', '#include "<temporary-header>.h"', sources[0])
    filename = fn.__name__ + ".cpu.txt"
    Path("runs", filename).write_text(source, encoding="utf-8")
    print(fn.__name__)
    for line in source.splitlines():
        if line.startswith(("    extern_kernels.", "    cpp_fused_", "    return (buf")):
            print(line)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    if fn in (single, pair):
        def body(text):
            # The compile counter in the AOT ID changes between runs.
            return re.sub(r"^# AOT ID:.*\n", "", text)
        old = (transform / "results" / filename).read_text(encoding="utf-8")
        print("    same listing as chapter 9 except AOT ID:", body(source) == body(old))
    results = actual if isinstance(actual, tuple) else (actual,)
    print("    row 0, cols 0 and 16", [(v[0, 0].item(), v[0, 16].item()) for v in results])
    if len(results) == 2:
        results[0][0, 0] += 1
        torch.testing.assert_close(results[1], expected[1], rtol=0, atol=0)
        first = results[0].clone()
        results[1][0, 0] += 2
        torch.testing.assert_close(results[0], first, rtol=0, atol=0)
    assert all(torch.equal(a, b) for a, b in zip(args, before))


if __name__ == "__main__":
    print(torch.__version__, torch.version.git_version, "CPU")
    torch.set_num_threads(1)
    Path("runs").mkdir(exist_ok=True)
    arrays = example()
    a, w, b = [torch.tensor(v, dtype=torch.float32) for v in arrays]
    x = torch.tensor(reference(arrays[0], arrays[1], [0]*17), dtype=torch.float32)
    t = torch.tensor(reference(*arrays), dtype=torch.float32)
    y = torch.tensor([[v-max(row) for v in row] for row in t.tolist()], dtype=torch.float32)
    inspect(one, (a, w, b), y)
    inspect(both, (a, w, b), (y, t))
    inspect(single, (x, b), y)
    inspect(pair, (x, b), (y, t))
    inspect(score_only, (a, w, b), t)
    inspect(with_product, (a, w, b), (x, t))
