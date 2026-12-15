"""Print and save one Coalesce transformation; optionally follow it to PTX.

No GPU is used. --lower needs the pinned Triton 3.8.0 Python environment.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[3]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=HERE / "transpose.mlir")
    parser.add_argument("--output", type=Path,
                        default=HERE.parent / "runs/coalescing")
    parser.add_argument("--triton-opt", type=Path,
                        default=WORKSPACE / "artifacts/builds/triton-3.8.0-opt/bin/triton-opt")
    parser.add_argument("--lower", action="store_true")
    args = parser.parse_args()
    source = args.input.resolve()
    output = args.output.resolve()
    tool = args.triton_opt.resolve()
    output.mkdir(parents=True, exist_ok=True)
    # Do not overwrite the input if it is itself a previous output file.
    if source in {output / "before.mlir", output / "after.mlir", output / "cleaned.mlir"}:
        parser.error("Use a different output directory to preserve the input.")

    commands = []

    def run(input_file, filename, *passes):
        command = [str(tool), str(input_file), *passes, "--verify-each"]
        result = subprocess.run(command, check=True, capture_output=True, text=True)
        path = output / filename
        path.write_text(result.stdout)
        commands.append(command)
        return path

    before = run(source, "before.mlir")
    after = run(before, "after.mlir", "--tritongpu-coalesce")
    cleaned = run(after, "cleaned.mlir", "--tritongpu-remove-layout-conversions")
    for title, path in [("Before Coalesce", before), ("After Coalesce", after),
                        ("After RemoveLayoutConversions", cleaned)]:
        print(f"\n{title}: {path}")
        for line in path.read_text().splitlines():
            if (line.startswith("#") or "ttg.convert_layout" in line
                    or " = tt.load " in line or "tt.store " in line):
                print(line)

    report = {
        "source": str(source),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "triton_opt": str(tool),
        "commands": commands,
        "phases": ["parse/verify", "Coalesce", "RemoveLayoutConversions"],
        "device_execution": False,
    }
    if args.lower:
        os.environ.setdefault("TRITON_CACHE_DIR", str(output / ".cache"))
        import triton
        from triton.backends.compiler import GPUTarget

        if triton.__version__ != "3.8.0":
            raise SystemExit(f"Expected Triton 3.8.0, found {triton.__version__}")
        ttgir = output / "lowering_input.ttgir"
        ttgir.write_text(cleaned.read_text())
        kernel = triton.compile(str(ttgir), target=GPUTarget("cuda", 89, 32),
                                options={"num_warps": 4, "num_stages": 1})
        (output / "kernel.ptx.txt").write_text(kernel.asm["ptx"])
        (output / "kernel.llir.txt").write_text(kernel.asm["llir"])
        memory = [line.strip() for line in kernel.asm["ptx"].splitlines()
                  if "ld.global" in line or "st.global" in line]
        report["lowering"] = {
            "triton": triton.__version__,
            "target": "sm_89", "input": "cleaned.mlir",
            "shared_bytes": kernel.metadata.shared,
            "global_memory_instructions": memory,
            "scope": "Enter the LLVM/toolchain stages from this TTGIR; no full TTGIR pipeline rerun.",
        }
        print("\nPTX global memory instructions:")
        print("\n".join(memory))
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
