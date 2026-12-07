"""Inspect symbolic indexing on CPU, or actual reduction tuning on CUDA."""
from __future__ import annotations

import argparse
import math
import os
import shutil
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

# A bundled compiled kernel can already contain a selected launcher. Give this
# observation process fresh caches so the candidate measurements remain visible.
_cache = tempfile.TemporaryDirectory(prefix="inductor-stage-codegen-")
os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(Path(_cache.name) / "inductor")
os.environ["TRITON_CACHE_DIR"] = str(Path(_cache.name) / "triton")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import bench_ms, compile_and_dump, gpu_info, new_run, save_json
import sympy
import torch
from torch._inductor.sizevars import SizeVarAllocator
from torch.utils._sympy.functions import FloorDiv, ModularIndexing


def index_cases(out):
    i, j = sympy.symbols("i j", integer=True, nonnegative=True)
    sv = SizeVarAllocator()
    expressions = [FloorDiv(16 * i + j, 16), ModularIndexing(16 * i + j, 1, 16)]
    rows = []
    for j_size in [16, 17]:
        for expr in expressions:
            result = sv.simplify_with_ranges(expr, {i: sympy.Integer(4), j: sympy.Integer(j_size)})
            for iv in range(4):
                for jv in range(j_size):
                    assert expr.subs({i: iv, j: jv}) == result.subs({i: iv, j: jv})
            rows.append({"range": {"i": 4, "j": j_size}, "before": str(expr), "after": str(result)})
    save_json(out / "report.json", {"torch": torch.__version__, "cases": rows})
    for row in rows:
        print(row)


def reduction(out, rows, cols, looped, autotune):
    from torch._inductor.runtime.triton_heuristics import CachingAutotuner
    from torch._inductor.codecache import PyCodeCache
    records = []
    original = CachingAutotuner.benchmark_all_configs

    def collect(self, *args, **kwargs):
        times = original(self, *args, **kwargs)
        records.append({"kernel": self.fn.__name__, "candidates": [
            {"kwargs": l.config.kwargs, "num_warps": l.config.num_warps,
             "num_stages": l.config.num_stages, "n_regs": l.n_regs,
             "n_spills": l.n_spills, "shared_bytes": l.shared,
             "ms": t if math.isfinite(t) else None}
            for l, t in times.items()]})
        return times

    def row_max(x):
        return x.amax(dim=1)

    torch.manual_seed(19)
    x = torch.randn(rows, cols, device="cuda")
    options = {"compile_threads": 1, "triton.cudagraphs": False,
               "autotune_local_cache": False, "autotune_remote_cache": False,
               "triton.autotune_at_compile_time": False,
               "use_static_cuda_launcher": False,
               "max_autotune": autotune,
               "triton.persistent_reductions": not looped}
    with torch.no_grad(), patch.object(CachingAutotuner, "benchmark_all_configs", collect):
        compiled, dump = compile_and_dump(row_max, (x,), out / "trace", options)
        for delta in [0, -2, 3]:
            torch.testing.assert_close(compiled(x + delta), row_max(x + delta), atol=0, rtol=0)
        code = Path(dump["output_code"])
        wrapper = next(m for m in reversed(PyCodeCache.modules)
                       if getattr(m, "__file__", None) and Path(m.__file__).read_bytes() == code.read_bytes())
        selected = {}
        for name in dump["triton_kernels"]:
            selected[name] = [{"kwargs": l.config.kwargs, "num_warps": l.config.num_warps,
                               "n_regs": l.n_regs, "n_spills": l.n_spills,
                               "shared_bytes": l.shared}
                              for l in getattr(wrapper, name).launchers]
        times = [bench_ms(compiled, x, rep=100) for _ in range(3)]
    shutil.copy2(code, out / "output_code.py")
    save_json(out / "report.json", {"environment": gpu_info(), "shape": [rows, cols],
              "options": options, "tuning": records, "selected": selected,
              "median_ms_samples": times, "exact_value_checks": 3})
    print("Candidates:", records)
    print("Selected:", selected)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("case", choices=["index", "reduction"])
    p.add_argument("--rows", type=int, default=4096)
    p.add_argument("--cols", type=int, default=1000)
    p.add_argument("--looped", action="store_true")
    p.add_argument("--autotune", action="store_true", help="expand the heuristic configuration set")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    out = a.out or new_run("stages", f"codegen-{a.case}")
    out.mkdir(parents=True, exist_ok=True)
    if a.case == "index":
        index_cases(out)
    else:
        if not torch.cuda.is_available():
            raise SystemExit("Reduction experiment requires CUDA")
        reduction(out, a.rows, a.cols, a.looped, a.autotune)
    print("Results:", out)


if __name__ == "__main__":
    main()
