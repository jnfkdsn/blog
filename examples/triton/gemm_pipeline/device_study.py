"""Full-grid GEMM: cubin resources, exact output checks, and independent timing.

Reuses kernel.py's GEMM and four configurations. Run collect_counters.py
separately; profiler replay durations are never used as benchmark times.
"""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import time

import sys
import triton
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gemm_pipeline import kernel as gemm
from labtools import resources as regs

HERE = Path(__file__).resolve().parent
SHAPE = (1024, 1024, 512)
NAMES = list(gemm.CONFIGS)[:4]


def save(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def device(torch):
    props = torch.cuda.get_device_properties(0)
    return {"name": props.name, "sm_count": props.multi_processor_count,
            "capability": list(torch.cuda.get_device_capability()),
            "torch": torch.__version__, "triton": triton.__version__,
            "nvidia_smi": subprocess.check_output([
                shutil.which("nvidia-smi") or "/usr/lib/wsl/lib/nvidia-smi",
                "--query-gpu=name,driver_version,pstate,clocks.sm,clocks.mem,temperature.gpu,utilization.gpu",
                "--format=csv,noheader"], text=True).strip()}


def inputs(torch, seed):
    torch.manual_seed(seed)
    m, n, k = SHAPE
    a = torch.randint(-2, 3, (m, k), device="cuda").half()
    b = torch.randint(-2, 3, (k, n), device="cuda").half()
    return a, b, torch.zeros(n, device="cuda")


def launcher(torch, name, kernel, data):
    m, n, _ = SHAPE
    bm, bn, *_ = gemm.CONFIGS[name]
    guarded = torch.full((m * n + 32,), -777., device="cuda")
    out = guarded[16:16 + m * n].view(m, n)
    grid = (triton.cdiv(m, bm), triton.cdiv(n, bn), 1)
    return (lambda: kernel[grid](*data, out)), out, guarded


def check(torch, kernels):
    checks = []
    for seed in (11, 37):
        data = inputs(torch, seed)
        reference = data[0].double() @ data[1].double()
        for name, kernel in kernels.items():
            launch, out, guarded = launcher(torch, name, kernel, data)
            launch()
            torch.cuda.synchronize()
            torch.testing.assert_close(out.double(), reference, atol=0, rtol=0)
            assert bool((guarded[:16] == -777).all() & (guarded[-16:] == -777).all())
            checks.append({"variant": name, "seed": seed, "exact": True, "guards": True})
    return checks


def compile_report(kernels, root):
    tools = Path(triton.__file__).parent / "backends/nvidia/bin"
    rows = {}
    for name, kernel in kernels.items():
        dest = root / name
        gemm.snapshot(kernel, dest)
        cubin = dest / "kernel.cubin"
        cubin.write_bytes(kernel.asm["cubin"])
        sass = subprocess.check_output([str(tools / "cuobjdump"), "-sass", str(cubin)], text=True)
        (dest / "kernel.sass.txt").write_text(sass)
        resource = subprocess.check_output([str(tools / "cuobjdump"), "-res-usage", str(cubin)], text=True)
        (dest / "resources.txt").write_text(resource)
        # Same ptxas flags as the pinned backend for this default options set.
        cmd = [str(tools / "ptxas"), "-v", "-lineinfo", "--regAllocOptLevel=2",
               "--gpu-name=sm_89", str(dest / "kernel.ptx"), "-o", str(dest / "reassembled.cubin")]
        proc = subprocess.run(cmd, text=True, capture_output=True, check=True)
        (dest / "ptxas.txt").write_text(proc.stdout + proc.stderr)
        res2 = subprocess.check_output([str(tools / "cuobjdump"), "-res-usage",
                                       str(dest / "reassembled.cubin")], text=True)
        sass2 = subprocess.check_output([str(tools / "cuobjdump"), "-sass",
                                        str(dest / "reassembled.cubin")], text=True)
        # Ignore only the container pathname printed by cuobjdump.
        canonical = lambda s: re.sub(r"(code|arch) for .*", r"\1", s)
        assert canonical(sass) == canonical(sass2), "ptxas flags changed SASS"
        assert resource == res2, "ptxas flags changed resources"
        opcodes = Counter(re.findall(r"/\*[0-9a-f]+\*/\s+(?:@!?P\d+\s+)?([A-Z][A-Z0-9_.]*)\s", sass))
        bm, bn, stages, limit, _ = gemm.CONFIGS[name]
        rows[name] = {"config": {"BM": bm, "BN": bn, "num_stages": stages, "maxnreg": limit},
                      "grid_ctas": (SHAPE[0] // bm) * (SHAPE[1] // bn),
                      **regs.resources(kernel), "sass_opcodes": dict(sorted(opcodes.items())),
                      "ptx_sha256": hashlib.sha256(kernel.asm["ptx"].encode()).hexdigest(),
                      "ptxas_command": cmd, "reassembled_sass_matches": True}
    if set(NAMES[2:]).issubset(kernels):
        # LLVM/PTX metadata for the register cap can only add the directive.
        clean = lambda s: re.sub(r"\s*\.maxnreg\s+\d+", "", s)
        same = clean(kernels[NAMES[2]].asm["ptx"]) == clean(kernels[NAMES[3]].asm["ptx"])
        rows[NAMES[3]]["ptx_same_as_uncapped_except_maxnreg"] = same
    return rows


def timing(torch, kernels, rounds, repeats):
    data = inputs(torch, 37)
    graphs, keep = {}, []
    for name, kernel in kernels.items():
        launch, out, guarded = launcher(torch, name, kernel, data)
        keep.extend([out, guarded])
        for _ in range(10):
            launch()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(repeats):
                launch()
        graphs[name] = graph
    torch.cuda.synchronize()
    end = time.monotonic() + 0.5
    while time.monotonic() < end:
        for graph in graphs.values():
            graph.replay()
        torch.cuda.synchronize()
    samples, order = {name: [] for name in kernels}, []
    names = list(kernels)
    for trial in range(rounds):
        sequence = names[trial % len(names):] + names[:trial % len(names)]
        if trial % 2:
            sequence = list(reversed(sequence))
        order.append(sequence)
        for name in sequence:
            graph = graphs[name]
            for _ in range(3):
                graph.replay()
            start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            graph.replay()
            stop.record()
            stop.synchronize()
            samples[name].append(start.elapsed_time(stop) * 1000 / repeats)
    return {"order": order, "rounds": rounds, "launches_per_graph": repeats,
            "priming_seconds": 0.5, "cache": "same inputs and per-variant output reused",
            "timer": "CUDA events / graph launches, profiler absent",
            "rows": [{"variant": name, "samples_us": values, "median_us": statistics.median(values),
                      "tflops": 2 * SHAPE[0] * SHAPE[1] * SHAPE[2] / (statistics.median(values) * 1e6)}
                     for name, values in samples.items()]}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["compile", "measure", "profile"], default="compile")
    ap.add_argument("--output", type=Path, default=HERE.parent / "runs/gemm-device")
    ap.add_argument("--variant", choices=NAMES)
    ap.add_argument("--rounds", type=int, default=7)
    ap.add_argument("--repeats", type=int, default=32)
    ap.add_argument("--label", default="measure")
    args = ap.parse_args()
    if args.mode == "profile" and not args.variant:
        ap.error("profile needs --variant")
    if args.rounds < 1 or args.repeats < 1:
        ap.error("rounds/repeats must be positive")
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("TRITON_CACHE_DIR", str(root / ".cache/triton"))
    import torch
    assert triton.__version__ == "3.8.0"
    assert torch.cuda.get_device_capability() == (8, 9)
    kernels = {name: gemm.compile_kernel(SHAPE, gemm.CONFIGS[name])
               for name in ([args.variant] if args.variant else NAMES)}
    for kernel in kernels.values():
        kernel._init_handles()
    if args.mode == "profile":
        launch, out, guarded = launcher(torch, args.variant, kernels[args.variant], inputs(torch, 37))
        torch.cuda.synchronize()
        torch.cuda.profiler.start()
        for _ in range(10):
            launch()
        torch.cuda.synchronize()
        launch()
        torch.cuda.synchronize()
        torch.cuda.profiler.stop()
        return
    report = {"shape": SHAPE, "device": device(torch), "checks": check(torch, kernels),
              "source_sha256": hashlib.sha256((HERE / "kernel.py").read_bytes()).hexdigest(),
              "reference_commit": "c01b6774b1865984607d89d89d3a10833de92037",
              "inputs": "contiguous FP16 integers in [-2, 2]; FP32 output; BK=32; no epilogue"}
    if args.mode == "compile":
        report["compiled"] = compile_report(kernels, root)
        save(root / "compile.json", report)
        print(json.dumps(report, indent=2))
    else:
        report["timing"] = timing(torch, kernels, args.rounds, args.repeats)
        report["device_after"] = device(torch)
        save(root / f"{args.label}.json", report)
        print(json.dumps(report["timing"]["rows"], indent=2))


if __name__ == "__main__":
    main()
