"""U0: establish the reference numbers that later experiments are compared with.

1. device facts (SMs, L2 size, memory);
2. achievable DRAM bandwidth from a large copy;
3. how a warm L2 inflates "bandwidth" for small tensors;
4. the fixed cost of one tiny kernel launch.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import DEVICE, bench_ms, gbps, gpu_info, new_run, save_json  # noqa: E402

import torch  # noqa: E402

def copy_curve():
    rows = []
    for mib in (1, 4, 16, 32, 64, 128, 256, 1024):
        n = mib * 2**20 // 4
        x = torch.randn(n, device=DEVICE)
        y = torch.empty_like(x)
        moved = 2 * x.numel() * 4  # read x + write y
        cold = bench_ms(y.copy_, x, flush_l2=True)
        warm = bench_ms(y.copy_, x, flush_l2=False)
        rows.append({"tensor_MiB": mib, "moved_MB": moved / 1e6,
                     "cold_ms": cold, "cold_GBps": gbps(moved, cold),
                     "warm_ms": warm, "warm_GBps": gbps(moved, warm)})
        del x, y
    return rows


def launch_cost():
    x = torch.randn(1, device=DEVICE)
    one = bench_ms(torch.neg, x, flush_l2=False)

    def ten(t):
        for _ in range(10):
            t = torch.neg(t)
        return t

    return {"one_tiny_kernel_ms": one, "ten_tiny_kernels_ms": bench_ms(ten, x, flush_l2=False)}


def main():
    out = new_run("baseline", "bandwidth")
    info = gpu_info()
    curve = copy_curve()
    launch = launch_cost()
    # Later units use 64 MiB tensors (2**24 fp32), larger than the 32 MiB L2.
    # Compare them with a copy of the same tensor size, measured right here.
    peak = next(r["cold_GBps"] for r in curve if r["tensor_MiB"] == 64)
    report = {"device": info, "copy": curve, "launch": launch,
              "reference_tensor_MiB": 64, "reference_dram_GBps": peak}
    save_json(out / "u0_report.json", report)
    print(f"Report: {out / 'u0_report.json'}")

    print(f"{info['device']}  sm={info['sm_count']}  L2={info['l2_bytes'] / 2**20:.0f} MiB  "
          f"torch={info['torch']}  triton={info['triton']}")
    print(f"{'tensor':>8} {'cold GB/s':>10} {'warm GB/s':>10}")
    for r in curve:
        print(f"{r['tensor_MiB']:>6}MiB {r['cold_GBps']:>10.1f} {r['warm_GBps']:>10.1f}")
    print(f"reference DRAM bandwidth (copy of 64 MiB tensors): {peak:.1f} GB/s")
    print(f"1 tiny kernel: {launch['one_tiny_kernel_ms'] * 1e3:.1f} us; "
          f"10 tiny kernels issued from Python: {launch['ten_tiny_kernels_ms'] * 1e3:.1f} us")


if __name__ == "__main__":
    main()
