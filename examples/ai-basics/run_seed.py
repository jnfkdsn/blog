"""Run with mlir-opt and mlir-runner on PATH. Nothing is written to the source tree."""
from pathlib import Path
import subprocess
import tempfile


def run(*args):
    return subprocess.run(args, text=True, check=True, stdout=subprocess.PIPE).stdout


def main():
    src = Path(__file__).with_name("seed.mlir")
    print(run("mlir-opt", "--version").strip())
    with tempfile.TemporaryDirectory() as d:
        cf = Path(d) / "seed.cf.mlir"
        llvm = Path(d) / "seed.llvm.mlir"
        cf.write_text(run("mlir-opt", src, "--convert-scf-to-cf"))
        llvm.write_text(run("mlir-opt", cf, "--convert-to-llvm",
                            "--reconcile-unrealized-casts"))
        for entry, expected in (("bias_last", 1), ("bias_first", 0), ("empty", 1)):
            value = run("mlir-runner", llvm, "-e", entry, "--entry-point-result=f32")
            if float(value) != expected:
                raise ValueError((entry, value, expected))
            print(entry, value.strip())
        print("\n=== After --convert-scf-to-cf ===")
        print(cf.read_text().strip())
        print("\n=== LLVM dialect ===")
        print(llvm.read_text().strip())


if __name__ == "__main__":
    main()
