"""Lower the very same post.mlir to a CPU object and a device kernel."""
from pathlib import Path
from subprocess import run
import re
import sys


def main(folder):
    folder.mkdir(parents=True, exist_ok=True)
    source = Path(__file__).resolve().with_name("post.mlir")

    def call(*args):
        run(args, cwd=folder, check=True)

    call("mlir-opt", source, "--convert-scf-to-cf", "--convert-cf-to-llvm",
         "--convert-arith-to-llvm", "--finalize-memref-to-llvm", "--convert-func-to-llvm",
         "--reconcile-unrealized-casts", "-o", "native.mlir")
    call("mlir-translate", "--mlir-to-llvmir", "native.mlir", "-o", "native.ll")
    call("llc", "--fp-contract=off", "-O2", "-filetype=obj", "-relocation-model=pic",
         "native.ll", "-o", "native.o")
    call("mlir-opt", source, "--gpu-map-parallel-loops", "--convert-parallel-loops-to-gpu",
         "--lower-affine", "--canonicalize", "--gpu-launch-sink-index-computations",
         "--gpu-kernel-outlining", "-o", "outline.mlir")
    call("mlir-opt", "outline.mlir", "--gpu-lower-to-nvvm-pipeline=cubin-chip=sm_80 "
         "cubin-features=+ptx70 cubin-format=isa opt-level=2 kernel-bare-ptr-calling-convention=true",
         "-o", "isa.mlir")
    # Extract this pipeline's single PTX text, not its generated host program.
    binary = (folder / "isa.mlir").read_text()
    text, = re.findall(r'assembly = "((?:[^"\\]|\\.)*)"', binary)
    ptx = re.sub(r'\\([0-9a-fA-F]{2}|.)',
                 lambda m: chr(int(m[1], 16)) if len(m[1]) == 2 else m[1], text).removesuffix("\0")
    assert ".entry post_kernel(" in ptx and ptx.count(".param .u64 .ptr") == 3
    (folder / "post.ptx").write_text(ptx)
    print("post.mlir -> native.o, outline.mlir -> sm_80 PTX with 3 pointers")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
