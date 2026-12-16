"""Inspect a TTGIR load/store case without running a device kernel."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess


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
