"""Run with the LLVM 20.1.8 bin directory as argument. Requires Clang on PATH."""
import ctypes as ct
from itertools import product
from pathlib import Path
import subprocess
import sys
import tempfile

from experiments.control_flow.paths import CHOOSE, REPEAT
from toycc.ir.paths import run


def evaluate(bin_dir, directory, name, source):
    mlir = subprocess.run([bin_dir / "mlir-opt", "--convert-to-llvm",
                           "--reconcile-unrealized-casts", "--verify-each"],
                          text=True, input=source, stdout=subprocess.PIPE, check=True).stdout
    llvm = subprocess.run([bin_dir / "mlir-translate", "--mlir-to-llvmir"],
                          text=True, input=mlir, stdout=subprocess.PIPE, check=True).stdout
    obj, lib = directory / (name + ".o"), directory / (name + ".so")
    subprocess.run([bin_dir / "llc", "-O0", "-filetype=obj", "-relocation-model=pic",
                    "-o", obj], input=llvm, text=True, check=True)
    subprocess.run(["clang", "-shared", obj, "-o", lib], check=True)
    module = ct.CDLL(str(lib))
    module.choose.argtypes = [ct.c_bool, ct.c_int32]
    module.repeat.argtypes = [ct.c_int32, ct.c_int32]
    module.choose.restype = module.repeat.restype = ct.c_int32
    return module


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Please enable assertions")
    tools = Path(sys.argv[1]).resolve()
    original = Path(__file__).with_name("merge.mlir").read_text()
    invalid = original.replace("return %x2", "return %x1")
    error = subprocess.run([tools / "mlir-opt"], text=True, input=invalid, capture_output=True)
    assert error.returncode and "does not dominate this use" in error.stderr
    print(error.stderr.splitlines()[0])
    twice = Path(__file__).with_name("twice.mlir")
    error = subprocess.run([tools / "mlir-opt", twice.name], cwd=twice.parent,
                           text=True, capture_output=True)
    assert error.returncode and "does not dominate this use" in error.stderr
    print(error.stderr.splitlines()[0])

    with tempfile.TemporaryDirectory() as tmp:
        lib = evaluate(tools, Path(tmp), "ok", original)
        xs = [-3, 0, 10, 41]
        for c, x in product((False, True), xs):
            assert lib.choose(c, x) == run(CHOOSE, c=c, x=x)[0] == x + int(c)
        for n, x in product((0, 1, 2, 5), xs):
            assert lib.repeat(n, x) == run(REPEAT, n=n, x=x)[0] == x + n
        print("8 choices and 16 loops agree with ordinary CFG and arithmetic")
        old_return = original.replace("return %x2", "return %x0")
        old = evaluate(tools, Path(tmp), "old_return", old_return)
        assert lib.choose(True, 10) == 11 and old.choose(True, 10) == 10
        print("choose(true,10): correct=11, original input=10")
        wrong = original.replace("^H(%step, %next", "^H(%step, %x")
        stale = evaluate(tools, Path(tmp), "stale", wrong)
        for n in range(3):
            good, old = lib.repeat(n, 10), stale.repeat(n, 10)
            assert (good, old) == (10 + n, 10)
            print(f"n={n}: correct={good}, stale={old}")
