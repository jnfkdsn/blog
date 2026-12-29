"""Run two real index maps with LLVM/MLIR 20.1.8 on x86-64 Linux."""
import argparse
import ctypes as c
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


def descriptor(rank):
    class Memref(c.Structure):
        _fields_ = [("base", c.c_void_p), ("start", c.c_void_p), ("offset", c.c_int64),
                    ("shape", c.c_int64 * rank), ("strides", c.c_int64 * rank)]

        def __init__(self, data):
            self.buffer = (c.c_float * 2**rank)(*data)
            addr = c.addressof(self.buffer)
            super().__init__(addr, addr, 0, (2,) * rank, (2, 1)[-rank:])
    return Memref


Matrix, Vector = descriptor(2), descriptor(1)


def stage(out, name, *cmd):
    text = subprocess.check_output(cmd, cwd=out, text=True)
    normalized = "\n".join(s.rstrip() for s in text.splitlines()).rstrip()
    (out / name).write_text(normalized + "\n")


def run(out):
    src = Path(__file__).with_name("bias.mlir").resolve()
    stage(out, "loops.mlir", "mlir-opt", src, "--convert-linalg-to-loops", "--lower-affine")
    stage(out, "llvm.mlir", "mlir-opt", "loops.mlir", "--convert-scf-to-cf",
          "--convert-cf-to-llvm", "--convert-arith-to-llvm", "--finalize-memref-to-llvm",
          "--convert-func-to-llvm", "--reconcile-unrealized-casts")
    stage(out, "bias.ll", "mlir-translate", "--mlir-to-llvmir", "llvm.mlir")
    stage(out, "bias.s.txt", "llc", "-O2", "-relocation-model=pic", "bias.ll", "-o", "-")
    subprocess.run(["cc", "-x", "assembler", "-shared", "bias.s.txt", "-o", "bias.so"],
                   cwd=out, check=True)
    lib = c.CDLL(str(out / "bias.so"))
    x, v = Matrix([1, 3, 5, 9]), Vector([-2, -7])
    for name, expected in [("row", [-1, 1, -2, 2]), ("column", [-1, -4, 3, 2])]:
        fn = getattr(lib, "_mlir_ciface_" + name)
        fn.argtypes = [c.POINTER(Matrix), c.POINTER(Vector), c.POINTER(Matrix)]
        fn.restype = None
        y = Matrix([float("nan")] * 4)
        fn(x, v, y)
        print(name, y.buffer[:])
        assert y.buffer[:] == expected
        assert x.buffer[:] == [1, 3, 5, 9] and v.buffer[:] == [-2, -7]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--save", type=Path)
    args = cli.parse_args()
    if args.save:
        args.save.mkdir(parents=True)
        run(args.save.resolve())
    else:
        with TemporaryDirectory() as folder:
            run(Path(folder))
