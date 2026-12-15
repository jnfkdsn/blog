"""Inspect per-thread values with native TritonGPU-to-LLVM lowering.

Run with Triton 3.8.0. This experiment compiles offline; it never launches a GPU.
The input is editable TTGIR. Default cases differ only in layout or warp count.
"""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import re
import subprocess

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[3]
COMMIT = "c01b6774b1865984607d89d89d3a10833de92037"


def observe(source, output, tool):
    import triton
    from triton._C.libtriton import gluon_ir, ir
    from triton.experimental.gluon.language import BlockedLayout
    from triton.tools import LinearLayout
    from triton.backends.compiler import GPUTarget

    if triton.__version__ != "3.8.0":
        raise RuntimeError("Use the pinned Triton 3.8.0 environment")
    text = source.read_text()
    size, warps = [int(re.search(key + r" = \[(\d+)\]", text)[1])
                   for key in ["sizePerThread", "warpsPerCTA"]]
    count, dtype = re.search(r"tensor<(\d+)x(f\d+), #layout>", text).groups()
    count = int(count)
    output.mkdir(parents=True, exist_ok=True)
    if source.resolve() == (output / "input.mlir").resolve():
        raise ValueError("Choose an output directory different from the input")
    (output / "input.mlir").write_text(text)
    ctx = ir.context()
    ir.load_dialects(ctx)
    builder = gluon_ir.GluonOpBuilder(ctx)
    native = builder.to_linear_layout(BlockedLayout([size], [32], [warps], [0])._to_ir(builder), [count])
    bases = list(zip(["register", "lane", "warp", "block"],
                     [native.reg_bases, native.lane_bases, native.warp_bases, native.block_bases]))
    layout = LinearLayout.from_bases(bases, ["dim0"], [count])
    mapping = []
    for values in itertools.product(*(range(1 << len(v)) for _, v in bases)):
        pos = dict(zip([k for k, _ in bases], values))
        mapping.append({**pos, "index": layout.apply(pos)["dim0"]})
    (output / "mapping.json").write_text(json.dumps(mapping, indent=2) + "\n")
    (output / "layout.txt").write_text(str(layout) + "\n")
    commands = []

    def run(src, dest, passes):
        cmd = [str(tool), str(output / src), *passes, "--verify-each"]
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        commands.append(cmd)
        (output / dest).write_text(result.stdout)

    run("input.mlir", "lowered.mlir", [
        "--allocate-shared-memory-nv=compute-capability=89 ptx-version=88",
        "--convert-triton-gpu-to-llvm=compute-capability=89 ptx-version=88",
        "--reconcile-unrealized-casts"])
    run("lowered.mlir", "cleaned.mlir", ["--canonicalize", "--cse"])

    # Keep the arithmetic unchanged and supply real loads/stores for offline PTX.
    header = text[:text.index("  tt.func")]
    ty = f"tensor<{count}x{dtype}, #layout>"
    pty = f"tensor<{count}x!tt.ptr<{dtype}>, #layout>"
    kernel = header + f'''  tt.func public @affine_kernel(%x: !tt.ptr<{dtype}> {{tt.divisibility = 16 : i32}}, %scale: !tt.ptr<{dtype}> {{tt.divisibility = 16 : i32}}, %bias: !tt.ptr<{dtype}> {{tt.divisibility = 16 : i32}}, %out: !tt.ptr<{dtype}> {{tt.divisibility = 16 : i32}}) {{
    %i = tt.make_range {{start = 0 : i32, end = {count} : i32}} : tensor<{count}xi32, #layout>
'''
    for name in ["x", "scale", "bias", "out"]:
        kernel += f"    %{name}base = tt.splat %{name} : !tt.ptr<{dtype}> -> {pty}\n"
        kernel += f"    %{name}ptr = tt.addptr %{name}base, %i : {pty}, tensor<{count}xi32, #layout>\n"
        if name != "out":
            kernel += f"    %{name}val = tt.load %{name}ptr : {pty}\n"
    kernel += f'''    %p = arith.mulf %xval, %scaleval : {ty}
    %r = arith.addf %p, %biasval : {ty}
    tt.store %outptr, %r : {pty}
    tt.return
  }}
}}
'''
    (output / "kernel.mlir").write_text(kernel)
    cache = output / ".cache"
    cache.mkdir(exist_ok=True)
    os.environ["TRITON_CACHE_DIR"] = str(cache.resolve())
    path = cache / "kernel.ttgir"
    path.write_text(kernel)
    compiled = triton.compile(str(path.resolve()), target=GPUTarget("cuda", 89, 32),
                              options={"num_warps": warps, "num_stages": 1, "enable_fp_fusion": False})
    for stage in ["llir", "ptx"]:
        (output / f"kernel.{stage}.txt").write_text(compiled.asm[stage])
    lowered = (output / "lowered.mlir").read_text()
    cleaned = (output / "cleaned.mlir").read_text()
    counts = lambda s: {op: s.count(" = " + op + " ") for op in
                         ["llvm.fmul", "llvm.fadd", "llvm.extractvalue", "llvm.insertvalue"]}
    report = {"commit": COMMIT, "triton": triton.__version__, "target": "sm_89",
              "shape": [count], "dtype": dtype, "size_per_thread": size, "num_warps": warps,
              "slots": 1 << len(native.reg_bases), "mapped_positions": len(mapping),
              "lowered_counts": counts(lowered), "cleaned_counts": counts(cleaned),
              "shared_bytes": compiled.metadata.shared, "enable_fp_fusion": False,
              "commands": commands, "device_execution": False,
              "input_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
              "observer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "tool_sha256": hashlib.sha256(tool.read_bytes()).hexdigest()}
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"{source.name}: {report['slots']} slots/thread; {report['lowered_counts']}")
    print(f"  native layout, lowering, cleanup and offline LLVM/PTX: {output}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cases", nargs="*", choices=None)
    p.add_argument("--input", type=Path)
    p.add_argument("--output", type=Path, default=HERE.parent / "runs/local_values")
    p.add_argument("--triton-opt", type=Path,
                   default=WORKSPACE / "artifacts/builds/triton-3.8.0-opt/bin/triton-opt")
    args = p.parse_args()
    if args.input:
        if args.cases:
            p.error("Use either --input or named cases")
        observe(args.input, args.output, args.triton_opt)
    else:
        for case in args.cases or ["strided", "contiguous", "two_warps"]:
            if case not in {"strided", "contiguous", "two_warps"}:
                p.error(f"Unknown case: {case}")
            observe(HERE / f"{case}.mlir", args.output / case, args.triton_opt)


if __name__ == "__main__":
    main()
