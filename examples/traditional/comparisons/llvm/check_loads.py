"""Chapter 8. Rebuild two LLVM 14 snapshots, run both, and check toy results."""
import ctypes as ct
from pathlib import Path
import re
import subprocess
import tempfile

from toycc.interpreter import View, compare
from toycc.frontend.source import compile_text
from toycc.ir.lower import lower

HERE = Path(__file__).resolve().parents[2]
Int = ct.c_int32
Pointer = ct.POINTER(Int)
Row = Int * 5


def run(*command):
    subprocess.run(command, cwd=HERE, check=True)


def build(directory):
    run("clang-14", "-std=c11", "-Wall", "-Wextra", "-pedantic-errors",
        "-S", "-emit-llvm", "-fno-discard-value-names", "-O0", "-Xclang",
        "-disable-O0-optnone", "comparisons/llvm/loads.c", "-o", "runs/loads.ll")
    libs = []
    previous = "runs/loads.ll"
    for stage, transform in (("before", "mem2reg"), ("after", "gvn")):
        path = f"runs/loads-{stage}.ll"
        run("opt-14", "-S", "-verify-each", "-passes=" + transform, previous, "-o", path)
        ir = (HERE / path).read_text()
        counts = {}
        for name in ("fell", "neighbor", "same"):
            body = ir.split("@" + name + "(", 1)[1].split("}", 1)[0]
            counts[name] = len(re.findall(r" = load i32,", body)), body.count("store i32 ")
        print(stage, "(loads, stores)", counts)
        # Compile from the corresponding snapshot, without adding an -O2 pipeline.
        lib_path = directory / (stage + ".so")
        run("clang-14", "-O0", "-fPIC", "-shared", path, "-o", lib_path)
        lib = ct.CDLL(str(lib_path))
        lib.fell.argtypes = [Pointer, Pointer]
        lib.neighbor.argtypes = lib.same.argtypes = [Pointer]
        lib.cell.argtypes = [ct.POINTER(Row), ct.c_long, ct.c_long]
        for fn in (lib.fell, lib.neighbor, lib.same, lib.cell):
            fn.restype = ct.c_int
        libs.append(lib)
        previous = path
    return libs


def at(buffer, index):
    return ct.cast(ct.byref(buffer, index * ct.sizeof(Int)), Pointer)


def verify(libs):
    functions, errors = compile_text((HERE / "programs" / "views.toy").read_text())
    if errors:
        raise ValueError(errors)
    graphs = {k: lower(v) for k, v in functions.items()}
    count = 0
    for old in (-(2**31), -1, 0, 7, 11, 2**31-1):
        for a in range(3):
            for b in range(3):
                cells = [3, 11, 9, 5]
                cells[a+1] = old
                after = cells.copy()
                after[b] = 7
                expected = (b == a+1 and 7 < old)
                args = [View(cells, a, 2), View(cells, b, 2)]
                assert compare(functions, graphs, "fell", args, cells) == (expected, [], after)
                for lib in libs:
                    buf = (Int * 4)(*cells)
                    result = lib.fell(at(buf, a), at(buf, b))
                    assert (result, list(buf)) == (int(expected), after)
                    if b == a or b == a+1:
                        buf = (Int * 4)(*cells)
                        special = lib.neighbor if b == a else lib.same
                        assert (special(at(buf, a)), list(buf)) == (int(expected), after)
                count += 1
    print(count, "fell cases: AST, CFG and both native versions agree on result and memory")
    print("neighbor and same agree with their corresponding calls to fell")
    matrix = (Row * 3)(*(Row(*(10*i+j for j in range(4)), -1) for i in range(3)))
    for lib in libs:
        for i in range(3):
            for j in range(4):
                assert lib.cell(matrix, i, j) == 10*i+j
    print("cell: 12 logical elements checked, cell(2,3) =", libs[1].cell(matrix, 2, 3))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Please enable assertions")
    (HERE / "runs").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        verify(build(Path(tmp)))
