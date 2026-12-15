"""Attribute affine address simplification to LLVM passes (CPU/offline only)."""

import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[3]
LLVM_REVISION = "5f07f818b51b786b0a87b4e514882600ecba112f"
TOOLS = WORKSPACE / "artifacts/cache/triton-build/llvm/llvm-5f07f818-ubuntu-x64-1/bin"
REFERENCE = HERE.parent / "results/target_toolchain/fusion_on/before_o3.llir"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(command):
    return subprocess.run([str(x) for x in command], check=True,
                          text=True, capture_output=True)


def normalize_module(path):
    text = path.read_text()
    text = re.sub(r"^; ModuleID = .*", "; ModuleID = 'affine-address-attribution'", text)
    path.write_text(text)


def scalar_projection(module):
    """Extract both element indices, preserving integer operations and flags.

    Replace sreg reads by host arguments; omit pointer arithmetic and memory
    operations. This checks address algebra, not the GPU kernel's memory effects.
    """
    body = module.split("define ptx_kernel void @affine", 1)[1].split("\n}", 1)[0]
    lines, indices = [], []
    replacements = {}
    for line in body.splitlines()[1:]:
        line = re.sub(r", !dbg !\d+", "", line)
        intrinsic = re.search(r"(%\d+) = (?:tail )?call i32 @llvm.nvvm.read.ptx.sreg.(ctaid|tid).x", line)
        if intrinsic:
            replacements[intrinsic[1]] = "%pid" if intrinsic[2] == "ctaid" else "%tid"
            continue
        if " = getelementptr " in line:
            index = re.search(r", i(32|64) (%\d+)$", line)
            if index is None:
                raise ValueError(f"Unexpected GEP: {line}")
            indices.append((index[1], index[2]))
            if len(indices) == 2:
                break
            continue
        if line.strip():
            if not re.match(r"\s*%\d+ = (mul|and|urem|udiv|shl|lshr|or|xor|add|sext) ", line):
                raise ValueError(f"Unexpected instruction in address slice: {line}")
            lines.append(line)
    if len(indices) != 2:
        raise ValueError("Expected two input element indices")

    def rename(text):
        return re.sub(r"%\d+", lambda m: replacements.get(m[0], "%v" + m[0][1:]), text)

    lines = [rename(line) for line in lines]
    for i, (width, value) in enumerate(indices):
        value = rename(value)
        if width == "32":
            lines.append(f"  %index{i} = sext i32 {value} to i64")
            value = f"%index{i}"
        lines += [f"  %out{i} = getelementptr i64, ptr %out, i64 {i}",
                  f"  store i64 {value}, ptr %out{i}, align 8"]
    return ("; Integer slice extracted from the real affine module.\n"
            "define void @addresses(i32 noundef range(i32 0, 2147483647) %pid, "
            "i32 noundef range(i32 0, 1024) %tid, ptr %out) {\n" +
            "\n".join(lines) + "\n  ret void\n}\n")


def check_addresses(dest, clang, stride):
    functions, libraries = [], []
    scratch = dest / "runs"
    scratch.mkdir(exist_ok=True)
    for label in ("before", "after_instcombine"):
        projection = dest / f"{label}_addresses.llir"
        projection.write_text(scalar_projection((dest / f"{label}.llir").read_text()))
        library = scratch / f"{label}.so"
        run([clang, "-x", "ir", "-O0", "-shared", "-fPIC", projection, "-o", library])
        lib = ctypes.CDLL(str(library.resolve()))
        libraries.append(lib)
        fn = lib.addresses
        fn.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.POINTER(ctypes.c_int64)]
        fn.restype = None
        functions.append(fn)
    pids = [0, 1, 2, 7, 255, 256, 65535, 8388607, 8388608, 16777215, 2147483646]
    output = (ctypes.c_int64 * 2)()
    for pid in pids:
        for tid in range(128):
            expected = [ctypes.c_int32(pid * stride + 2 * tid + i).value for i in range(2)]
            for fn in functions:
                fn(pid, tid, output)
                if list(output) != expected:
                    raise AssertionError((stride, pid, tid, list(output), expected))
    return {"input_pairs": len(pids) * 128, "indices_per_input": 2,
            "pids": pids, "tid_range": [0, 127], "passed": True,
            "scope": "CPU execution of extracted integer slice before/after; signed i32 GEP indices including wraparound"}


def capture_pipeline(out, reference):
    """Run the original Triton compile with its real pass instrumentation."""
    dest = out / "pipeline"
    scratch = dest / "runs"
    scratch.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, LLVM_IR_ENABLE_DUMP="1", TRITON_ALWAYS_COMPILE="1",
               TRITON_CACHE_DIR=str((scratch / "cache").resolve()))
    code = ("import sys; from pathlib import Path; sys.path.insert(0, sys.argv[1]); "
            "import triton; assert triton.__version__ == '3.8.0'; "
            "import observe; observe.capture(Path(sys.argv[2]), 256, True)")
    result = subprocess.run([sys.executable, "-c", code, str(HERE), str(dest)],
                            env=env, text=True, capture_output=True)
    (scratch / "full_trace.txt").write_text(result.stderr)
    result.check_returncode()
    if sha(dest / "before_o3.llir") != sha(reference):
        raise AssertionError("Fresh compiler input differs from reference; inspect versions/input first")
    headers = list(re.finditer(r"^; (\*\*\* IR Dump After .*? \*\*\*)\n", result.stderr, re.M))
    selected = []
    wanted = ["EarlyCSEPass", "IPSCCPPass", "InstCombinePass", "ReassociatePass", "GVNPass"]
    for i, header in enumerate(headers):
        body = result.stderr[header.end():headers[i + 1].start() if i + 1 < len(headers) else len(result.stderr)]
        function = re.search(r"define ptx_kernel void @affine[^\n]*\{\n.*?\n}", body, re.S)
        if function is None:
            continue
        pass_name = header[1].split(" After ")[1].split(" on ")[0]
        if pass_name not in wanted:
            continue
        wanted.remove(pass_name)
        filename = f"{len(selected) + 1:02d}_{pass_name}.txt"
        (dest / filename).write_text("; " + header[1] + "\n" + function[0] + "\n")
        selected.append({"pass": pass_name, "snapshot": filename})
    if wanted:
        raise AssertionError(f"Missing actual pipeline snapshots: {wanted}")
    report = {"triton": "3.8.0", "llvm_revision": LLVM_REVISION,
              "input_sha256": sha(reference), "fresh_input_matches_reference": True,
              "instrumentation": "LLVM_IR_ENABLE_DUMP=1 on observe.capture(BLOCK=256, fusion=True)",
              "snapshots": selected, "gpu_executed": False,
              "scope": "first occurrence of selected passes in the actual Triton O3 pipeline; .txt files are function excerpts"}
    (dest / "report.json").write_text(json.dumps(report, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tools", type=Path, default=TOOLS, help="matching LLVM bin directory")
    parser.add_argument("--input", type=Path, default=REFERENCE)
    parser.add_argument("--strides", type=int, nargs="+", default=[256, 128, 255])
    parser.add_argument("--out", type=Path, default=HERE / "runs/attribution")
    parser.add_argument("--capture-pipeline", action="store_true", help="requires Triton 3.8.0 Python; still no GPU execution")
    args = parser.parse_args()
    if any(s < 1 or s >= 2**31 for s in args.strides):
        parser.error("strides must be positive signed i32 constants")
    args.out.mkdir(parents=True, exist_ok=True)
    original = args.input.read_text()
    marker = "mul i32 %8, 256"
    if original.count(marker) != 1:
        parser.error("expected the saved BLOCK=256 affine pre-O3 input")
    report = {"source_input_sha256": sha(args.input), "expected_llvm_package_revision": LLVM_REVISION,
              "opt_version": run([args.tools / "opt", "--version"]).stdout.strip(),
              "opt_sha256": sha(args.tools / "opt"), "cases": {}, "gpu_executed": False,
              "scope": "counterfactual program stride in saved LLVM IR; fixed 256-element local layout; no multi-CTA memory execution",
              "commands": ["opt -S -passes=instcombine -verify-each before.llir -o after_instcombine.llir",
                           "llc -mtriple=nvptx64-nvidia-cuda -mcpu=sm_89 -mattr=+ptx88 -nvptx-short-ptr -O3 after_instcombine.llir -o kernel.ptx",
                           "clang -x ir -O0 -shared -fPIC *_addresses.llir -o runs/*.so (one file at a time)"]}
    for stride in args.strides:
        dest = args.out / f"stride{stride}"
        dest.mkdir(exist_ok=True)
        (dest / "before.llir").write_text(original.replace(marker, f"mul i32 %8, {stride}"))
        run([args.tools / "opt", "-S", "-passes=instcombine", "-verify-each",
             dest / "before.llir", "-o", dest / "after_instcombine.llir"])
        normalize_module(dest / "after_instcombine.llir")
        run([args.tools / "llc", "-mtriple=nvptx64-nvidia-cuda", "-mcpu=sm_89",
             "-mattr=+ptx88", "-nvptx-short-ptr", "-O3", dest / "after_instcombine.llir",
             "-o", dest / "kernel.ptx"])
        report["cases"][str(stride)] = {
            "input_sha256": sha(dest / "before.llir"),
            "output_sha256": sha(dest / "after_instcombine.llir"),
            "address_check": check_addresses(dest, args.tools / "clang", stride)}
        print(f"stride={stride}: verified IR, generated PTX, checked 1408 CPU address pairs")
    if args.capture_pipeline:
        capture_pipeline(args.out, args.input)
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
