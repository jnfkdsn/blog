"""Change one CPU Inductor heuristic. This probe uses private APIs of 2.7.1.

Run in a fresh, single-purpose Python process. It logs decisions by temporarily
wrapping a method, leaves its answer unchanged and never edits the installation.
"""
import os
import platform
import re
import tempfile
from unittest.mock import patch


def experiment():
    import torch
    from torch._inductor import config, ir
    from torch._inductor.utils import run_and_get_code

    def center(x, b):
        t = x + b
        return t - t.amax(dim=1, keepdim=True)

    def record(self, users):
        decision = original(self, users)
        if isinstance(self.data, ir.Pointwise):
            ops = sorted(self.data.inner_fn_opcount().used_ops)
            print("pointwise", ops, "users", users, "reads", self.num_reads(),
                  "realize", decision)
            if ops == ["add", "load"]:
                decisions.append((users, self.num_reads(), decision))
        return decision

    print("Python", platform.python_version(), "CPU", platform.machine())
    print("PyTorch", torch.__version__, torch.version.git_version)
    print("default realize_reads_threshold", config.realize_reads_threshold)
    torch.set_num_threads(1)
    x = torch.tensor([[-6., 0., -6.], [2., 3., -1.]], dtype=torch.float32)
    b = torch.tensor([1., -2., 2.], dtype=torch.float32)
    original = ir.StorageBox.should_realize_on_reuse

    for threshold in (4, 2, 1):
        print(f"\n=== threshold {threshold} ===")
        torch._dynamo.reset()
        decisions = []
        with (patch.object(ir.StorageBox, "should_realize_on_reuse", record),
              config.patch(realize_reads_threshold=threshold, fx_graph_cache=False)):
            fn = torch.compile(center, backend="inductor", fullgraph=True, dynamic=False)
            output, codes = run_and_get_code(fn, x, b)
        assert decisions == [(2, 2, 2 > threshold)], decisions
        torch.testing.assert_close(output, center(x, b), rtol=0, atol=0)
        print("Y", output.tolist())
        src, = codes
        call = re.search(r"^def call\(args\):.*?(?=^def |\Z)", src, re.S | re.M)
        kernels = re.findall(r'^extern "C"[^\n]*void kernel\(.*?^}', src, re.S | re.M)
        if not call or not kernels:
            raise RuntimeError("Inspect the new generated format.")
        print(call.group().strip())
        print("\n".join(kernels))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as cache:
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = cache
        os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "1"
        experiment()
