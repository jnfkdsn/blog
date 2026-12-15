"""Print native AxisInfo facts; optionally follow a copy kernel to PTX.

Requires the pinned triton-opt with --test-print-alignment. --lower also
requires the Triton 3.8.0 Python environment. No GPU is used.
"""

import argparse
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


def read_facts(source, diagnostics):
    """Associate native remarks with the original source names and functions."""
    lines = source.read_text().splitlines()
    functions = []
    current = ""
    for line in lines:
        match = re.search(r"tt.func(?: public)? @([\w]+)", line)
        if match:
            current = match[1]
        functions.append(current)
    headers = list(re.finditer(r"^.*?:(\d+):\d+: remark: ", diagnostics, re.M))
    facts = []
    for i, header in enumerate(headers):
        row = int(header[1]) - 1
        chunk = diagnostics[header.end():headers[i + 1].start() if i + 1 < len(headers) else None]
        info = re.search(r"=> contiguity = \[([^]]*)\], divisibility = \[([^]]*)\], "
                         r"constancy = \[([^]]*)\], constant_value = (<none>|-?\d+)", chunk)
        name = re.search(r"%([\w]+)\s*=", lines[row])
        if info is None or name is None:
            raise ValueError(f"Could not parse native remark for source line {row + 1}")
        vectors = [[int(x.strip()) for x in info[g].split(",") if x.strip()] for g in [1, 2, 3]]
        facts.append({"function": functions[row], "value": name[1], "line": row + 1,
                      "contiguity": vectors[0], "divisibility": vectors[1], "constancy": vectors[2],
                      "constant_value": None if info[4] == "<none>" else int(info[4])})
    if not facts:
        raise ValueError("No AxisInfo remarks found")
    return facts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=HERE / "copy.mlir")
    parser.add_argument("--output", type=Path, default=HERE.parent / "runs/axis_info")
    parser.add_argument("--triton-opt", type=Path,
                        default=WORKSPACE / "artifacts/builds/triton-3.8.0-opt/bin/triton-opt")
    parser.add_argument("--shift", type=int, default=0)
    parser.add_argument("--limit-multiple", type=int, default=16)
    parser.add_argument("--lower", action="store_true")
    args = parser.parse_args()
    if args.shift < 0 or args.limit_multiple < 1 or args.limit_multiple & (args.limit_multiple - 1):
        parser.error("shift must be nonnegative; limit-multiple must be a positive power of two")
    output = args.output.resolve()
    source = args.input.resolve()
    if source == output / "input.mlir":
        parser.error("Choose another output directory to preserve the input")
    output.mkdir(parents=True, exist_ok=True)
    original = source.read_text()
    is_copy = "tt.func public @copy(" in original
    if not is_copy and (args.lower or args.shift != 0 or args.limit_multiple != 16):
        parser.error("--lower, --shift and --limit-multiple are for copy.mlir")
    text = original
    if is_copy:
        text = text.replace("dense<0> : tensor<128xi32", f"dense<{args.shift}> : tensor<128xi32")
        text = text.replace("%n: i32 {tt.divisibility = 16 : i32}",
                            f"%n: i32 {{tt.divisibility = {args.limit_multiple} : i32}}")
        text = re.sub(r"^//.*\n", "", text, flags=re.M)
        text = (f"// Copy X[u+{args.shift}] to Y[u+{args.shift}], u=128*pid+j, u<N.\n"
                f"// Both allocations hold at least N+{args.shift} f32 elements, aligned to 16 bytes.\n"
                f"// N is nonnegative and a multiple of {args.limit_multiple}; indices fit signed i32.\n" + text)
    input_file = output / "input.mlir"
    input_file.write_text(text)
    commands = []

    def run(path, filename, *passes):
        cmd = [str(args.triton_opt.resolve()), str(path), *passes, "--verify-each"]
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        commands.append(cmd)
        (output / filename).write_text(result.stdout)
        return result

    analyzed = run(input_file, "verified.mlir", "--test-print-alignment")
    (output / "analysis.txt").write_text(analyzed.stderr)
    facts = read_facts(input_file, analyzed.stderr)
    (output / "facts.json").write_text(json.dumps(facts, indent=2) + "\n")
    table = ["function/value | contiguity | divisibility | constancy | constant_value"]
    for fact in facts:
        table.append(f"{fact['function']}/%{fact['value']} | {fact['contiguity']} | "
                     f"{fact['divisibility']} | {fact['constancy']} | {fact['constant_value']}")
    print("\n".join(table))
    (output / "facts.txt").write_text("\n".join(table) + "\n")
    report = {"reference_source_commit": COMMIT, "command": [sys.executable, *sys.argv],
              "commands": commands, "input_sha256": hashlib.sha256(text.encode()).hexdigest(),
              "observer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "triton_opt_sha256": hashlib.sha256(args.triton_opt.read_bytes()).hexdigest(),
              "fact_count": len(facts), "device_execution": False}
    if is_copy:
        report["configuration"] = {"shift": args.shift, "limit_multiple": args.limit_multiple,
                                   "shape": [128], "num_warps": 1, "target": "sm_89"}
        after = run(input_file, "after_coalesce.mlir", "--tritongpu-coalesce")
        run(output / "after_coalesce.mlir", "cleaned.mlir", "--tritongpu-remove-layout-conversions")
        report["coalesced_layouts"] = [line for line in after.stdout.splitlines() if "#ttg.blocked" in line]
        report["memory_operations"] = [line.strip() for line in after.stdout.splitlines()
                                       if "tt.load " in line or "tt.store " in line]
        print("\nAfter Coalesce:")
        print("\n".join(report["coalesced_layouts"] + report["memory_operations"]))
    if args.lower:
        os.environ.setdefault("TRITON_CACHE_DIR", str(output / ".cache"))
        import triton
        from triton.backends.compiler import GPUTarget
        if triton.__version__ != "3.8.0":
            parser.error(f"Expected Triton 3.8.0, got {triton.__version__}")
        cache = output / ".cache"
        cache.mkdir(exist_ok=True)
        ttgir = cache / "input.ttgir"
        ttgir.write_text((output / "cleaned.mlir").read_text())
        compiled = triton.compile(str(ttgir), target=GPUTarget("cuda", 89, 32),
                                  options={"num_warps": 1, "num_stages": 1})
        (output / "kernel.ptx.txt").write_text(compiled.asm["ptx"])
        memory = [line.strip() for line in compiled.asm["ptx"].splitlines()
                  if "ld.global" in line or "st.global" in line]
        report["lowering"] = {"triton": triton.__version__, "target": "sm_89", "memory_instructions": memory}
        print("\nPTX global memory instructions:\n" + "\n".join(memory))
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nSaved native remarks, fact table and IR to {output}")


if __name__ == "__main__":
    main()
