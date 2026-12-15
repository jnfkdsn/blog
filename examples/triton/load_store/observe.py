"""Compile editable memory TTGIR and inspect mask/address vectorization.

Default compilation is offline. --gpu separately runs numerical checks and
alternating CUDA-event timing on the current device, which must be sm_89.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import subprocess

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[3]
CASES = ["wide", "mask2", "mask1", "address1", "half"]
COMMIT = "c01b6774b1865984607d89d89d3a10833de92037"


def compile_case(source, output, tool):
    import triton
    from triton.backends.compiler import GPUTarget
    if triton.__version__ != "3.8.0":
        raise RuntimeError("Use Triton 3.8.0")
    output.mkdir(parents=True, exist_ok=True)
    if source.resolve() == (output / "input.mlir").resolve():
        raise ValueError("Choose an output directory different from the input")
    text = source.read_text()
    (output / "input.mlir").write_text(text)
    commands = []
    for filename, passes in [
        ("axis.mlir", ["--test-print-alignment"]),
        ("lowered.mlir", ["--allocate-shared-memory-nv=compute-capability=89 ptx-version=88",
                          "--convert-triton-gpu-to-llvm=compute-capability=89 ptx-version=88",
                          "--reconcile-unrealized-casts"]),
    ]:
        cmd = [str(tool), str(source), *passes, "--verify-each"]
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        commands.append(cmd)
        (output / filename).write_text(result.stdout)
        (output / (filename + ".diagnostics.txt")).write_text(result.stderr)
    cache = output / ".cache"
    cache.mkdir(exist_ok=True)
    os.environ["TRITON_CACHE_DIR"] = str(cache.resolve())
    path = cache / "copy.ttgir"
    path.write_text(text)
    kernel = triton.compile(str(path.resolve()), target=GPUTarget("cuda", 89, 32),
                            options={"num_warps": 1, "num_stages": 1})
    for stage in ["llir", "ptx"]:
        (output / f"kernel.{stage}.txt").write_text(kernel.asm[stage])
    selected = [line.strip() for line in kernel.asm["ptx"].splitlines()
                if any(op in line for op in ["ld.global", "st.global", "setp.", "mov.u32", "mov.b32"])]
    shape = int(re.search(r"end = (\d+)", text)[1])
    n_multiple = int(re.search(r"%n: i32 \{tt.divisibility = (\d+)", text)[1])
    dtype = re.search(r"%x: !tt.ptr<(f\d+)>", text)[1]
    report = {"commit": COMMIT, "triton": triton.__version__, "target": "sm_89",
              "shape": shape, "dtype": dtype, "n_multiple": n_multiple,
              "commands": commands, "selected_ptx": selected,
              "loads": [x for x in selected if "ld.global" in x],
              "stores": [x for x in selected if "st.global" in x],
              "shared_bytes": kernel.metadata.shared, "device_execution": False,
              "input_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
              "observer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "tool_sha256": hashlib.sha256(tool.read_bytes()).hexdigest()}
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(source.name, report["loads"], report["stores"])
    return kernel, report


def device_checks(compiled, output, timing_elements):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; offline results are saved separately")
    if torch.cuda.get_device_capability() != (8, 9):
        raise RuntimeError("These artifacts target sm_89; use a matching device")
    checks = []
    for name, (kernel, report) in compiled.items():
        block = report["shape"]
        multiple = report["n_multiple"]
        dtype = torch.float16 if report["dtype"] == "f16" else torch.float32
        for n in sorted({multiple, block - multiple, block, block + multiple, 3 * block - multiple}):
            # A padded, distinct output exposes other=-7; guard elements detect
            # writes beyond the specified full-tile output contract.
            x = (torch.arange(n, device="cuda", dtype=torch.int32) % 97).to(dtype)
            padded = ((n + block - 1) // block) * block
            out = torch.full((padded + 16,), 91, dtype=dtype, device="cuda")
            kernel[(padded // block, 1, 1)](x, out, n)
            expected = torch.full_like(out, 91)
            expected[:n] = x
            expected[n:padded] = -7
            torch.testing.assert_close(out, expected, rtol=0, atol=0)
            checks.append({"case": name, "n": n, "padded": padded,
                           "values_other_guard": "passed"})
    # Same real addresses, shapes and f32 bytes; only compiler assumptions differ.
    names = [name for name in ["wide", "mask2", "mask1", "address1"] if name in compiled]
    if timing_elements % 128:
        raise ValueError("Timing element count must be a multiple of 128")
    x = torch.arange(timing_elements, device="cuda", dtype=torch.float32)
    y = torch.empty_like(x)
    for name in names:
        k = compiled[name][0]
        for _ in range(20):
            k[(timing_elements // 128, 1, 1)](x, y, timing_elements)
    torch.cuda.synchronize()
    samples = {name: [] for name in names}
    repetitions = 30
    for round_id in range(8):
        order = names[round_id % len(names):] + names[:round_id % len(names)] if names else []
        for name in order:
            k = compiled[name][0]
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(repetitions):
                k[(timing_elements // 128, 1, 1)](x, y, timing_elements)
            end.record()
            end.synchronize()
            samples[name].append(start.elapsed_time(end) / repetitions)
    if names:
        torch.testing.assert_close(y, x, rtol=0, atol=0)
    useful_bytes = 2 * timing_elements * 4
    timing = {name: {"samples_ms": times, "median_ms": statistics.median(times),
                     "useful_GB_s": useful_bytes / statistics.median(times) / 1e6}
              for name, times in samples.items()}
    result = {"gpu": torch.cuda.get_device_name(), "capability": list(torch.cuda.get_device_capability()),
              "torch": torch.__version__, "cuda_build": torch.version.cuda,
              "device_execution": True, "numerical_checks": checks,
              "timing_elements": timing_elements, "useful_bytes": useful_bytes,
              "warmups_per_case": 20, "rounds": 8, "launches_per_round": repetitions,
              "timing": timing, "timing_method": "CUDA events, rotating case order; compilation and allocation excluded; same buffers reused",
              "traffic_scope": "Useful input/output bytes, not hardware DRAM counters",
              "inputs": {name: report["input_sha256"] for name, (_, report) in compiled.items()}}
    (output / "gpu.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"GPU: {len(checks)} numerical cases passed; timing:", timing)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cases", nargs="*")
    p.add_argument("--input", type=Path)
    p.add_argument("--output", type=Path, default=HERE.parent / "runs/load_store")
    p.add_argument("--triton-opt", type=Path, default=WORKSPACE / "artifacts/builds/triton-3.8.0-opt/bin/triton-opt")
    p.add_argument("--gpu", action="store_true")
    p.add_argument("--timing-elements", type=int, default=16 * 1024 * 1024)
    args = p.parse_args()
    if args.input:
        if args.cases:
            p.error("Use either --input or named cases")
        compiled = {args.input.stem: compile_case(args.input, args.output, args.triton_opt)}
    else:
        if set(args.cases) - set(CASES):
            p.error("Unknown case name")
        compiled = {case: compile_case(HERE / f"{case}.mlir", args.output / case, args.triton_opt)
                    for case in args.cases or CASES}
    if args.gpu:
        device_checks(compiled, args.output, args.timing_elements)


if __name__ == "__main__":
    main()
