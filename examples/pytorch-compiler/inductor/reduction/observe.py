"""Compile row maximum, inspect the launched configurations and compare with eager."""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common import bench_ms, compile_and_dump, gpu_info, new_run, save_json

import torch
from torch._inductor.codecache import PyCodeCache


CASES = {
    "short": (4096, 1000, {}),
    "short_loop": (4096, 1000, {"triton.persistent_reductions": False}),
    "long": (4096, 8193, {}),
    "split": (4, 1048576, {"triton.cooperative_reductions": False}),
    "unsplit": (4, 1048576, {"triton.cooperative_reductions": False, "split_reductions": False}),
    "exercise": (2048, 3001, {}),
}


def row_max(x):
    return x.amax(dim=1)


@torch.no_grad()
def observe(name, out):
    rows, cols, options = CASES[name]
    torch.manual_seed(0)
    x = -(1 + torch.rand((rows, cols), dtype=torch.float32, device="cuda"))
    x[::2, -1] = -0.5
    compiled, dump = compile_and_dump(row_max, (x,), out / name, options=options)
    torch.testing.assert_close(compiled(x), row_max(x), atol=0, rtol=0)
    # Match the wrapper that produced the dump, even when two cases use the same kernel name.
    code = Path(dump["output_code"])
    wrapper = next(m for m in reversed(PyCodeCache.modules)
                   if Path(m.__file__).read_bytes() == code.read_bytes())
    configs = {}
    for kernel in dump["triton_kernels"]:
        (launcher,) = getattr(wrapper, kernel).launchers
        cfg = launcher.config
        configs[kernel] = {**cfg.kwargs, "num_warps": cfg.num_warps}
    elapsed = bench_ms(compiled, x)
    result = {"case": name, "shape": [rows, cols], "dtype": "float32",
              "options": options, "exact_match_with_eager": True,
              "launcher_configs": configs, "median_ms": elapsed,
              "output_code": str(code.relative_to(out))}
    print(f"{name} {rows}×{cols} | {configs} | {elapsed:.3f} ms\n  {code}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="*", metavar="CASE", help=", ".join(CASES))
    args = parser.parse_args()
    names = args.cases or list(CASES)
    unknown = set(names) - CASES.keys()
    if unknown:
        parser.error(f"Unknown cases: {sorted(unknown)}. Choose from {list(CASES)}")
    out = new_run("reduction", "row-max")
    report = {"device": gpu_info(), "torch_commit": torch.version.git_version,
              "timing": "common.bench_ms, CUDA events, do_bench median, warmup=50 ms, rep=200 ms, flush_l2=True",
              "cases": [observe(name, out) for name in names]}
    save_json(out / "report.json", report)
    print(out / "report.json")


if __name__ == "__main__":
    main()
