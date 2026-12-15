"""Compile five versions on CPU and print selected, unedited parts of the wrapper.

Run this file in a fresh Python process. See README.md for the pinned version.
"""
import os
import platform
import re
import tempfile


def experiment():
    import torch
    from torch._inductor.utils import run_and_get_code

    print("Python", platform.python_version(), "CPU", platform.machine())
    print("PyTorch", torch.__version__, torch.version.git_version)
    torch.set_num_threads(1)

    def center(x, b, kind):
        t = x + b
        y = t - t.amax(dim=1, keepdim=True)
        if kind == "view":
            return y, t[:, 0]
        if kind == "copy":
            return y, t[:, 0].clone()
        if kind == "whole":
            return y, t
        return (y,)

    x = torch.tensor([[-6, 0, -6], [2, 3, -1]], dtype=torch.float32)
    b = torch.tensor([1, -2, 2], dtype=torch.float32)
    # A fresh layout with the same logical values.
    xt = x.t().contiguous().t()
    assert torch.equal(x, xt) and xt.stride() == (1, 2)
    y = torch.tensor([[-3., 0., -2.], [0., -2., -2.]])
    t = torch.tensor([[-5., -2., -4.], [3., 1., 1.]])
    print("X", x.tolist(), "b", b.tolist())
    for case in ("only", "view", "copy", "whole", "strided"):
        data, kind = (xt, "only") if case == "strided" else (x, case)
        print(f"\n=== {case} ===  X.stride={data.stride()}")
        expected = center(data, b, kind)
        fn = torch.compile(center, backend="inductor", dynamic=False, fullgraph=True)
        actual, codes = run_and_get_code(fn, data, b, kind)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        assert torch.equal(actual[0], y)
        if len(actual) == 2:
            assert torch.equal(actual[1], t if case == "whole" else t[:, 0])

        for who, outputs in (("eager", expected), ("compiled", actual)):
            for i, out in enumerate(outputs):
                print(f"{who}[{i}]", out.tolist(), "stride", out.stride(),
                      "logical bytes", out.numel() * out.element_size(),
                      "storage bytes", out.untyped_storage().nbytes())

        # Read the C++ body, not just the generated operator name. Print no
        # machine-specific cache paths or unrelated preamble.
        if len(codes) != 1:
            raise RuntimeError(f"Expected one generated wrapper, got {len(codes)}")
        src = codes[0]
        wrapper = re.search(r"^def call\(args\):.*?(?=^def |\Z)", src, re.S | re.M)
        kernels = re.findall(r'^extern "C"[^\n]*void kernel\(.*?^}', src, re.S | re.M)
        if not wrapper or not kernels:
            raise RuntimeError("Generated format differs. Inspect run_and_get_code output.")
        print(wrapper.group().strip())
        print("\n".join(kernels))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as cache:
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = cache
        os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "1"
        experiment()
