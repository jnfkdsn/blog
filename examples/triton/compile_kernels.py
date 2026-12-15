"""Small kernels for the Triton compiler chapters. Offline target: NVIDIA sm_89."""

import argparse
import json
import os
from pathlib import Path
from statistics import median

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource


@triton.jit
def tile_copy(x, y, ROW_STRIDE: tl.constexpr, COL_STRIDE: tl.constexpr):
    row = tl.arange(0, 32)[:, None]
    col = tl.arange(0, 32)[None, :]
    value = tl.load(x + row * ROW_STRIDE + col * COL_STRIDE)
    tl.store(y + row * 32 + col, value)


@triton.jit
def row_sum(x, y, n, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    values = tl.load(x + row * n + col, col < n, other=0.)
    tl.store(y + row, tl.sum(values, axis=0))


@triton.jit
def dot_loop(a, b, c, k):
    m = tl.arange(0, 32)
    n = tl.arange(0, 32)
    r = tl.arange(0, 32)
    acc = tl.full((32, 32), 0, tl.float32)
    for t in range(0, k, 32):
        ar = tl.load(a + m[:, None] * k + t + r[None, :])
        br = tl.load(b + (t + r[:, None]) * 32 + n[None, :])
        acc = tl.dot(ar, br, acc)
    tl.store(c + m[:, None] * 32 + n[None, :], acc)


def compile_examples(output):
    target = GPUTarget("cuda", 89, 32)
    copy_sig = {"x": "*fp32", "y": "*fp32", "ROW_STRIDE": "constexpr", "COL_STRIDE": "constexpr"}
    sum_sig = {"x": "*fp32", "y": "*fp32", "n": "i32", "BLOCK": "constexpr"}
    dot_sig = {"a": "*fp16", "b": "*fp16", "c": "*fp32", "k": "i32"}
    cases = [
        ("row_read", tile_copy, copy_sig, {"ROW_STRIDE": 32, "COL_STRIDE": 1}, 4, 1),
        ("col_read", tile_copy, copy_sig, {"ROW_STRIDE": 1, "COL_STRIDE": 32}, 4, 1),
        ("sum_one_warp", row_sum, sum_sig, {"BLOCK": 1024}, 1, 1),
        ("sum_four_warps", row_sum, sum_sig, {"BLOCK": 1024}, 4, 1),
        ("dot_one_stage", dot_loop, dot_sig, {}, 4, 1),
        ("dot_three_stages", dot_loop, dot_sig, {}, 4, 3),
    ]
    for name, fn, sig, constants, warps, stages in cases:
        # The examples use aligned base pointers. dot_loop also uses k divisible by 32.
        attrs = {(i,): [["tt.divisibility", 16]] for i, ty in enumerate(sig.values()) if ty.startswith("*")}
        if fn is dot_loop:
            attrs[(3,)] = [["tt.divisibility", 32]]
        src = ASTSource(fn, sig, constexprs=constants, attrs=attrs)
        kernel = triton.compile(src, target=target, options={"num_warps": warps, "num_stages": stages})
        folder = output / name
        folder.mkdir(parents=True, exist_ok=True)
        for ext in ("ttir", "ttgir", "llir", "ptx"):
            (folder / f"kernel.{ext}").write_text(kernel.asm[ext])
        (folder / "kernel.cubin").write_bytes(kernel.asm["cubin"])
        print(f"{name}: {folder} (shared memory {kernel.metadata.shared} bytes)")


def check_values(device):
    import torch

    if device == "cpu" and os.getenv("TRITON_INTERPRET") != "1":
        raise SystemExit("Set TRITON_INTERPRET=1 before starting the CPU check.")
    x = torch.arange(1024, device=device, dtype=torch.float32).reshape(32, 32)
    for strides, expected in [((32, 1), x), ((1, 32), x.T)]:
        out = torch.empty_like(x)
        tile_copy[(1,)](x, out, *strides, num_warps=4, num_stages=1)
        torch.testing.assert_close(out, expected)
    rows = torch.arange(3 * 1000, device=device, dtype=torch.float32).reshape(3, 1000) % 13 - 6
    for warps in (1, 4):
        out = torch.empty(3, device=device)
        row_sum[(3,)](rows, out, 1000, 1024, num_warps=warps, num_stages=1)
        torch.testing.assert_close(out, rows.sum(1))
    a = (torch.arange(32 * 128, device=device).reshape(32, 128) % 7 - 3).half()
    b = (torch.arange(128 * 32, device=device).reshape(128, 32) % 5 - 2).half()
    for stages in (1, 3):
        out = torch.empty((32, 32), device=device)
        dot_loop[(1,)](a, b, out, 128, num_warps=4, num_stages=stages)
        torch.testing.assert_close(out, a.float() @ b.float())
    print(f"Six numerical checks passed on {device}.")


def benchmark_sum():
    import torch

    rows, cols = 8192, 1000
    x = torch.randn(rows, cols, device="cuda")
    out = torch.empty(rows, device="cuda")
    reference = x.sum(1)
    samples = {1: [], 4: []}

    def launch(warps):
        row_sum[(rows,)](x, out, cols, 1024, num_warps=warps, num_stages=1)

    for warps in samples:
        for _ in range(5):
            launch(warps)
        torch.testing.assert_close(out, reference, rtol=1e-4, atol=1e-4)
    torch.cuda.synchronize()
    for round_id in range(6):
        for warps in ((1, 4) if round_id % 2 == 0 else (4, 1)):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(30):
                launch(warps)
            end.record()
            end.synchronize()
            samples[warps].append(start.elapsed_time(end) / 30)
    print(json.dumps({"device": torch.cuda.get_device_name(), "triton": triton.__version__,
                      "shape": [rows, cols], "milliseconds": samples,
                      "median_ms": {w: median(t) for w, t in samples.items()}}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--output", type=Path, help="Compile all six variants into this directory.")
    action.add_argument("--check", choices=["cpu", "cuda"], help="Compare results with PyTorch.")
    action.add_argument("--benchmark", action="store_true", help="Time the two row reductions on CUDA.")
    args = parser.parse_args()
    if args.output:
        compile_examples(args.output)
    elif args.check:
        check_values(args.check)
    else:
        benchmark_sum()
