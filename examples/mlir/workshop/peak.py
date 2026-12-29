"""A separate MLIR reduction for inspecting bufferization without a student compiler."""
from pathlib import Path
import subprocess
import sys
import tempfile

from frontend import HERE
from native import CheckError, check_tools, run


def lower(ir, dest):
    buffers = dest / "buffers.mlir"
    loops = dest / "loops.mlir"
    run(["mlir-opt", ir, "--one-shot-bufferize", "-o", buffers])
    run(["mlir-opt", buffers, "--buffer-deallocation-pipeline", "--convert-linalg-to-loops",
         "-o", loops])
    return loops


def compile_loops(loops, dest, level="-O0"):
    llvm = dest / "llvm.mlir"
    text = dest / "program.ll"
    obj = dest / "program.o"
    run(["mlir-opt", loops, "--convert-scf-to-cf", "--convert-to-llvm",
         "--reconcile-unrealized-casts", "-o", llvm])
    run(["mlir-translate", "--mlir-to-llvmir", llvm, "-o", text])
    run(["llc", level, "-filetype=obj", "-relocation-model=pic", text, "-o", obj])
    return obj


def main():
    check_tools()
    runs = HERE / "runs"
    runs.mkdir(exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="peak-", dir=runs))
    print("记录", root, flush=True)
    source = (HERE / "arrays/peak.mlir").read_text(encoding="utf-8")
    if source.count("restrict writable") != 1:
        raise CheckError("需要原来的初值权限对照")
    for label, permission in (("writable", "restrict writable"), ("readonly", "restrict")):
        dest = root / label
        dest.mkdir()
        ir = dest / "source.mlir"
        ir.write_text(source.replace("restrict writable", permission), encoding="utf-8")
        obj = compile_loops(lower(ir, dest), dest)
        run(["cc", "-std=c11", HERE / "host/peak.c", obj, "-o", dest / "call"])
        actual = run([dest / "call"])
        (dest / "actual.txt").write_text(actual, encoding="utf-8")
        print(label, actual, sep="\n", end="")
        lines = actual.splitlines()
        if len(lines) != 4:
            raise CheckError(f"{label} 应有四次归约结果")
        for n, result in enumerate((2, 2, 12, 12)):
            # Writable permits reuse. It does not require it.
            line = lines[n]
            if not line.startswith(f"n={n} result={result} seed=") or (
                    label == "readonly" and line != f"n={n} result={result} seed=2"):
                raise CheckError(f"{label} n={n} 的归约结果或只读初值错误")
    bad = source.replace("restrict writable", "writable")
    rejection = subprocess.run(["mlir-opt", "--one-shot-bufferize"], input=bad,
                               text=True, capture_output=True, timeout=60)
    (root / "no-restrict.log").write_text(rejection.stderr, encoding="utf-8")
    if rejection.returncode != 1 or "without `restrict`" not in rejection.stderr:
        raise CheckError("未得到预期的 restrict 诊断")
    print("无 restrict 的版本在 One-Shot 分析处被拒绝")


if __name__ == "__main__":
    try:
        main()
    except (CheckError, OSError, subprocess.TimeoutExpired) as e:
        sys.exit(f"[check] {e}")
