"""Fresh-process cache observations, isolated from the other experiments."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path


def worker(out, phase):
    # Configure caches before importing torch. This script intentionally does
    # not import common.py, which disables FX caching for IR observation.
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(out / "cache" / "inductor")
    os.environ["TRITON_CACHE_DIR"] = str(out / "cache" / "triton")
    os.environ["TORCHINDUCTOR_FX_GRAPH_CACHE"] = "0" if phase == "kernel_cache" else "1"
    os.environ["TORCHINDUCTOR_AUTOGRAD_CACHE"] = "0"
    import torch
    from torch._dynamo.utils import counters
    from torch._inductor.runtime.autotune_cache import AutotuneCache

    cache_reads = []
    original_read = AutotuneCache.read_best

    def observe_read(self, meta, configs):
        result = original_read(self, meta, configs)
        cache_reads.append({"hit": result is not None,
                            "candidate_count": len(configs),
                            "selected": None if result is None else {
                                "kwargs": result.kwargs, "num_warps": result.num_warps}})
        return result

    # This worker exits after one phase; the observation changes no source file.
    AutotuneCache.read_best = observe_read

    def fn(x):
        return x.sin() + x.cos()

    n = 1048576 if phase != "changed_shape" else 524288
    torch.manual_seed(23)
    x = torch.randn(n, device="cuda")
    torch.cuda.synchronize()
    counters.clear()
    compiled = torch.compile(fn, fullgraph=True, dynamic=False, options={
        "compile_threads": 1, "triton.cudagraphs": False,
        "fx_graph_cache": phase != "kernel_cache",
    })
    t0 = time.perf_counter()
    y = compiled(x)
    torch.cuda.synchronize()
    first_s = time.perf_counter() - t0
    torch.testing.assert_close(y, fn(x))
    new_x = x + 0.5
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    y2 = compiled(new_x)
    torch.cuda.synchronize()
    next_s = time.perf_counter() - t0
    torch.testing.assert_close(y2, fn(new_x))
    row = {"phase": phase, "torch": torch.__version__, "commit": torch.version.git_version,
           "device": torch.cuda.get_device_name(), "shape": [n],
           "first_call_seconds": first_s, "next_call_seconds": next_s,
           "counters": {k: dict(v) for k, v in counters.items() if v},
           "autotune_files": [str(p.relative_to(out / "cache"))
                              for p in (out / "cache").rglob("*.best_config")],
           "autotune_cache_reads": cache_reads,
           "autotune_records": {str(p.relative_to(out / "cache")): json.loads(p.read_text())
                                for p in (out / "cache").rglob("*.best_config")},
           "value_checks": 2}
    (out / f"{phase}.json").write_text(json.dumps(row, indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path)
    p.add_argument("--worker", choices=["cold", "graph_cache", "kernel_cache", "changed_shape"])
    a = p.parse_args()
    out = (a.out or Path(__file__).resolve().parent / "runs" /
           (datetime.now().strftime("%Y%m%d-%H%M%S-%f") + "-cache")).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if a.worker:
        worker(out, a.worker)
        return
    if (out / "cache").exists():
        raise SystemExit("Choose a new --out directory so the cold phase starts with an empty cache.")
    rows = []
    for phase in ["cold", "graph_cache", "kernel_cache", "changed_shape"]:
        with (out / f"{phase}.log").open("w") as log:
            subprocess.run([sys.executable, __file__, "--out", str(out), "--worker", phase],
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        row = json.loads((out / f"{phase}.json").read_text())
        rows.append(row)
        print(phase, "first/next seconds", row["first_call_seconds"], row["next_call_seconds"],
              "cache counters", row["counters"].get("inductor", {}), flush=True)
    (out / "report.json").write_text(json.dumps(rows, indent=2))
    print("Results:", out)


if __name__ == "__main__":
    main()
