"""Observe one native RemoveLayoutConversions pass; optionally compile kernels.

Run from blog with the pinned tools. No GPU is accessed. --lower accepts
the pointer-input forward/boundary kernels, while tensor test functions
are intended for IR observation.
"""

import argparse
import difflib
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[3]
COMMIT = "c01b6774b1865984607d89d89d3a10833de92037"


def counts(text):
    operations = re.findall(r"(?:=\s*|^\s*)(ttg\.convert_layout|tt\.make_range|"
                            r"tt\.splat|tt\.load|tt\.store|arith\.addf|arith\.addi|"
                            r"arith\.sitofp|arith\.extf|math\.sin|scf\.for)\b", text, re.M)
    return {name: operations.count(name) for name in sorted(set(operations))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=HERE / "forward.mlir")
    parser.add_argument("--output", type=Path,
                        default=HERE.parent / "runs/layout_propagation")
    parser.add_argument("--triton-opt", type=Path,
                        default=WORKSPACE / "artifacts/builds/triton-3.8.0-opt/bin/triton-opt")
    parser.add_argument("--lower", action="store_true")
    args = parser.parse_args()
    source, output, tool = args.input.resolve(), args.output.resolve(), args.triton_opt.resolve()
    if source in {output / n for n in ["input.mlir", "before.mlir", "after.mlir"]}:
        parser.error("Choose a different output directory to preserve the input")
    output.mkdir(parents=True, exist_ok=True)
    (output / "input.mlir").write_bytes(source.read_bytes())
    commands = []

    def run(path, name, *passes):
        cmd = [str(tool), str(path), *passes, "--verify-each"]
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        commands.append(cmd)
        dest = output / name
        dest.write_text(result.stdout)
        if result.stderr:
            (output / (name + ".diagnostics.txt")).write_text(result.stderr)
        return dest

    before = run(output / "input.mlir", "before.mlir")
    after = run(before, "after.mlir", "--tritongpu-remove-layout-conversions")
    allocation = {}
    for phase, path in [("before", before), ("after", after)]:
        allocated = run(path, phase + ".allocated.mlir",
                        "--allocate-shared-memory-nv=compute-capability=89 ptx-version=88")
        allocation[phase] = int(re.search(r"ttg.shared = (\d+)", allocated.read_text())[1])
    diff = "".join(difflib.unified_diff(before.read_text().splitlines(True),
                                      after.read_text().splitlines(True),
                                      fromfile="before.mlir", tofile="after.mlir"))
    (output / "changes.diff.txt").write_text(diff)
    report = {
        "reference_source_commit": COMMIT,
        "command": [sys.executable, *sys.argv],
        "native_commands": commands,
        "input_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "observer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "triton_opt_sha256": hashlib.sha256(tool.read_bytes()).hexdigest(),
        "counts": {"before": counts(before.read_text()), "after": counts(after.read_text())},
        "allocated_shared_bytes": allocation,
        "device_execution": False,
    }
    print(diff)
    print(json.dumps(report["counts"], indent=2))
    print("Allocated shared bytes:", allocation)
    if args.lower:
        import triton
        from triton.backends.compiler import GPUTarget
        from triton._C import libtriton
        if triton.__version__ != "3.8.0":
            raise RuntimeError("Use the pinned Triton 3.8.0 environment")
        report["triton"] = triton.__version__
        report["libtriton_sha256"] = hashlib.sha256(Path(libtriton.__file__).read_bytes()).hexdigest()
        os.environ["TRITON_CACHE_DIR"] = str(output / ".cache")
        report["lowering"] = {}
        for phase, path in [("before", before), ("after", after)]:
            text = path.read_text()
            if re.search(r"tt.return\s+%", text):
                raise ValueError("Use --lower with forward.mlir or boundary.mlir; tensor-returning functions are IR-only examples")
            warps = int(re.search(r'"ttg.num-warps"\s*=\s*(\d+)', text)[1])
            ttgir = output / ".cache" / (phase + ".ttgir")
            ttgir.parent.mkdir(exist_ok=True)
            ttgir.write_text(text)
            kernel = triton.compile(str(ttgir), target=GPUTarget("cuda", 89, 32),
                                    options={"num_warps": warps, "num_stages": 1})
            for ext in ["llir", "ptx"]:
                (output / (phase + "." + ext + ".txt")).write_text(kernel.asm[ext])
            tokens = ["ld.global", "st.global", "shfl.", "ld.shared", "st.shared", "bar.sync", "bar.warp"]
            lines = [line.strip() for line in kernel.asm["ptx"].splitlines()
                     if any(t in line for t in tokens)]
            report["lowering"][phase] = {
                "shared_bytes": kernel.metadata.shared,
                "instruction_counts": {t: sum(t in line for line in lines) for t in tokens},
                "selected_ptx": lines,
            }
            print(phase, "shared bytes:", kernel.metadata.shared)
            print("\n".join(lines))
        report["lowering_scope"] = "Fixed before/after TTGIR -> LLVM/toolchain, sm_89; no TTGIR optimization rerun"
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print("Saved input, native before/after IR and changes in", output)


if __name__ == "__main__":
    main()
