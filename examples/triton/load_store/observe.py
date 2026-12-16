"""Compile editable memory TTGIR and inspect mask/address vectorization.

Default compilation is offline. --gpu separately runs numerical checks and
alternating CUDA-event timing on the current device, which must be sm_89.
"""
import argparse
import sys
import json
from pathlib import Path
import statistics

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[3]
CASES = ["wide", "mask2", "mask1", "address1", "half"]
sys.path.insert(0, str(HERE.parent))
from labtools.memory import compile_case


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
