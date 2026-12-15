"""Coalesce -> SASS -> GPU counters and separate CUDA-event timing (Triton 3.8.0).

See README.md. All generated files default to the ignored examples/triton/runs.
--mode profile runs ten warmups and one measured kernel inside ProfilerStart/Stop.
The paired NCU command skips those ten warmups before collecting one launch.
"""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import time

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[3]
VARIANTS = ("initial", "coalesced", "weak_alignment")


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def compile_variant(name, root, tool):
    import triton
    from triton.backends.compiler import GPUTarget

    dest = root / name
    dest.mkdir(parents=True, exist_ok=True)
    source = (HERE / "batched_transpose.mlir").read_text()
    if name == "weak_alignment":
        source = source.replace("%src: !tt.ptr<f32> {tt.divisibility = 16",
                                "%src: !tt.ptr<f32> {tt.divisibility = 4")
    source = source.replace("@copy_tile", f"@transpose_{name}")
    (dest / "input.mlir").write_text(source)
    commands = []

    def run(input_path, output_name, *passes):
        command = [str(tool), str(input_path), *passes, "--verify-each"]
        result = subprocess.run(command, text=True, capture_output=True, check=True)
        path = dest / output_name
        path.write_text(result.stdout)
        commands.append(command)
        return path

    before = run(dest / "input.mlir", "before.mlir")
    selected = before
    if name != "initial":
        after = run(before, "after.mlir", "--tritongpu-coalesce")
        selected = run(after, "cleaned.mlir", "--tritongpu-remove-layout-conversions")
    ttgir = dest / "lowering_input.ttgir"
    ttgir.write_text(selected.read_text())
    kernel = triton.compile(str(ttgir), target=GPUTarget("cuda", 89, 32),
                            options={"num_warps": 4, "num_stages": 1})
    for ext in ("ptx", "llir"):
        (dest / f"kernel.{ext}.txt").write_text(kernel.asm[ext])
    scratch = root / ".cache" / name
    scratch.mkdir(parents=True, exist_ok=True)
    cubin = scratch / "kernel.cubin"
    cubin.write_bytes(kernel.asm["cubin"])
    bins = Path(triton.__file__).parent / "backends/nvidia/bin"
    for flag, filename in (("--dump-sass", "kernel.sass.txt"),
                           ("--dump-resource-usage", "resources.txt")):
        (dest / filename).write_text(subprocess.check_output(
            [str(bins / "cuobjdump"), flag, str(cubin)], text=True))
    # Reassemble with the same optimization flags used by the fixed backend.
    command = [str(bins / "ptxas"), "-lineinfo", "-v", "--regAllocOptLevel=2",
               "--gpu-name=sm_89", str(dest / "kernel.ptx.txt"),
               "-o", str(scratch / "reassembled.cubin")]
    assembly = subprocess.run(command, capture_output=True, text=True, check=True)
    (dest / "ptxas.txt").write_text(assembly.stderr)
    sass = (dest / "kernel.sass.txt").read_text()
    row = {"selected_ir": selected.name, "shared_bytes": kernel.metadata.shared,
           "input_sha256": hashlib.sha256(source.encode()).hexdigest(),
           "cubin_sha256": hashlib.sha256(kernel.asm["cubin"]).hexdigest(),
           "commands": commands, "ptxas_command": command,
           "sass_global_instructions": [s.strip() for s in sass.splitlines()
                                        if re.search(r"\b(?:LDG|STG)\.", s)]}
    save(dest / "compile.json", row)
    return kernel, row


def device_info(torch):
    lib = ctypes.CDLL("libcuda.so.1")
    l2 = ctypes.c_int()
    # CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE = 38.
    assert lib.cuDeviceGetAttribute(ctypes.byref(l2), 38, torch.cuda.current_device()) == 0
    return {"torch": torch.__version__, "name": torch.cuda.get_device_name(),
            "capability": list(torch.cuda.get_device_capability()),
            "l2_bytes": l2.value,
            "nvidia_smi": subprocess.check_output([
                shutil.which("nvidia-smi") or "/usr/lib/wsl/lib/nvidia-smi", "--query-gpu=name,driver_version,pstate,temperature.gpu,"
                "clocks.sm,clocks.mem,power.draw,utilization.gpu,memory.used",
                "--format=csv"], text=True)}


def check(kernels, torch):
    rows = []
    for name, kernel in kernels.items():
        for tiles in (1, 3, 97):
            n = tiles * 1024
            x = torch.arange(n, device="cuda", dtype=torch.float32)
            expected = x.reshape(tiles, 32, 32).transpose(1, 2).contiguous()
            for valid in (0, 1, 17, 31, 32):
                # Aligned input/output with guards on both sides.
                backing = torch.full((n + 64,), -777., device="cuda")
                out = backing[32:-32]
                kernel[(tiles, 1, 1)](x, out, valid)
                torch.cuda.synchronize()
                target = expected.clone()
                target[:, :, valid:] = 0
                torch.testing.assert_close(out.reshape_as(target), target, rtol=0, atol=0)
                assert bool((backing[:32] == -777).all())
                assert bool((backing[-32:] == -777).all())
                rows.append({"variant": name, "tiles": tiles, "valid_cols": valid,
                             "exact": True, "guards": True})
    return rows


def buffers(torch, mib):
    n = mib * 1024 * 1024 // 4
    x = (torch.arange(n, device="cuda", dtype=torch.int32) % 65521).to(torch.float32)
    out = torch.empty_like(x)
    return x, out, n // 1024


def timing(kernels, torch, sizes, rounds, repeats):
    results = []
    for mib in sizes:
        x, out, tiles = buffers(torch, mib)
        expected = x.reshape(tiles, 32, 32).transpose(1, 2).contiguous()
        graphs = {}
        for name, kernel in kernels.items():
            kernel[(tiles, 1, 1)](x, out, 32)
            torch.testing.assert_close(out.reshape_as(expected), expected, rtol=0, atol=0)
            # The graph removes Python submission gaps between small launches.
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(10):
                    kernel[(tiles, 1, 1)](x, out, 32)
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                for _ in range(repeats):
                    kernel[(tiles, 1, 1)](x, out, 32)
            graphs[name] = graph
        # Only x/out remain as the measured tensor working set.
        del expected
        records = {name: [] for name in kernels}
        names = list(kernels)
        # Allow normal frequency ramp-up before the first recorded sample.
        # No application clock/power setting is changed.
        deadline = time.perf_counter() + 0.5
        while time.perf_counter() < deadline:
            for graph in graphs.values():
                graph.replay()
            torch.cuda.synchronize()
        for r in range(rounds):
            order = names[r % len(names):] + names[:r % len(names)]
            for name in order:
                graph = graphs[name]
                for _ in range(3):
                    graph.replay()
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                graph.replay()
                end.record()
                end.synchronize()
                records[name].append(start.elapsed_time(end) / repeats)
        for name, samples in records.items():
            median = statistics.median(samples)
            results.append({"variant": name, "input_mib": mib, "tiles": tiles,
                            "read_plus_write_bytes": 2 * x.numel() * 4,
                            "ms": samples, "median_ms": median,
                            "useful_GB_per_s": 2 * x.numel() * 4 / median / 1e6})
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("compile", "measure", "profile"), default="compile")
    ap.add_argument("--output", type=Path, default=HERE.parent / "runs/coalescing-device")
    ap.add_argument("--triton-opt", type=Path,
                    default=WORKSPACE / "artifacts/builds/triton-3.8.0-opt/bin/triton-opt")
    ap.add_argument("--variant", choices=VARIANTS)
    ap.add_argument("--sizes-mib", nargs="+", type=int, default=[2, 128])
    ap.add_argument("--rounds", type=int, default=7)
    ap.add_argument("--repeats", type=int, default=32)
    args = ap.parse_args()
    if min(args.sizes_mib) <= 0 or max(args.sizes_mib) > 1024 or args.rounds <= 0 or args.repeats <= 0:
        ap.error("Use 1..1024 MiB, positive rounds/repeats.")
    if args.mode == "profile" and (not args.variant or len(args.sizes_mib) != 1):
        ap.error("profile requires one --variant and one --sizes-mib")
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("TRITON_CACHE_DIR", str(root / ".cache/triton"))
    import triton
    assert triton.__version__ == "3.8.0", triton.__version__
    names = [args.variant] if args.variant else VARIANTS
    kernels, compiled = {}, {}
    for name in names:
        kernels[name], compiled[name] = compile_variant(name, root, args.triton_opt.resolve())
    report = {"triton": triton.__version__, "target": "sm_89", "compiled": compiled}
    if args.mode != "compile":
        import torch
        if torch.cuda.get_device_capability() != (8, 9):
            raise SystemExit("This experiment's fixed target is sm_89.")
        report["device"] = device_info(torch)
        if args.mode == "profile":
            x, out, tiles = buffers(torch, args.sizes_mib[0])
            kernel = kernels[args.variant]
            torch.cuda.synchronize()
            torch.cuda.profiler.start()
            for _ in range(10):
                kernel[(tiles, 1, 1)](x, out, 32)
            torch.cuda.synchronize()
            kernel[(tiles, 1, 1)](x, out, 32)
            torch.cuda.synchronize()
            torch.cuda.profiler.stop()
            print(json.dumps({"variant": args.variant, "tiles": tiles, "profiled_launches": 1}))
            return
        report["checks"] = check(kernels, torch)
        report["measurement"] = {
            "rounds": args.rounds, "launches_per_graph": args.repeats,
            "order": "rotate variants each round", "warmup_graph_replays": 3,
            "initial_graph_warmup_seconds_per_size": 0.5,
            "cache": "same input/output reused, no explicit flush; 10 kernel warmups at capture",
            "timer": "CUDA events around one graph replay, divided by launch count",
            "profiling": "separate process; no profiler in this timing run"}
        report["timing"] = timing(kernels, torch, args.sizes_mib, args.rounds, args.repeats)
        report["device_after"] = device_info(torch)
        for name, kernel in kernels.items():
            compiled[name].update(registers=kernel.n_regs, spill_words=kernel.n_spills)
    save(root / f"{args.mode}.json", report)
    print(json.dumps({"mode": args.mode, "output": str(root),
                      "checks": len(report.get("checks", [])), "timing": report.get("timing", [])}, indent=2))


if __name__ == "__main__":
    main()
