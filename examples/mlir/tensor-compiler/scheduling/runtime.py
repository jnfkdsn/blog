"""Use chapter 44's caller, including its ownership and padding checks."""
from pathlib import Path
import ctypes as ct
from itertools import product
from random import Random
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
LLVM = Path(os.environ["LLVM"]).resolve()
BIN, LIB = LLVM / "bin", LLVM / "lib"
RUN = ROOT / "runs"
BUFFERS = ROOT.parent / "buffers"
sys.path.insert(0, str(BUFFERS))
import native

I, Mat, Input = native.I, native.Mat, native.Input
ONE = "--one-shot-bufferize=bufferize-function-boundaries"


def run(*cmd, text=None):
    return subprocess.run(cmd, input=text, capture_output=False, stdout=subprocess.PIPE,
                          text=True, check=True).stdout


def opt(text, *args):
    return run(BIN/"mlir-opt", "--verify-each", *args, text=text)


def compile_cpu(name, text, tensor=True, parallel=False, tool=BIN/"mlir-opt"):
    """Build each module in its own DSO, without writing to the baseline lab."""
    if tensor:
        buf = run(tool, "--verify-each", ONE, text=text)
        (RUN/(name+"-buf.mlir")).write_text(buf)
        flags = ["--scf-forall-to-for"] if parallel else []
        text = opt(buf, *flags, "--buffer-deallocation-pipeline",
                   "--convert-bufferization-to-memref", "--convert-linalg-to-loops",
                   "--expand-strided-metadata")
    dialect = opt(text, "--lower-affine", "--canonicalize", "--cse",
                  "--convert-scf-to-cf", "--llvm-request-c-wrappers",
                  "--convert-to-llvm", "--reconcile-unrealized-casts")
    ll = run(BIN/"mlir-translate", "--mlir-to-llvmir", text=dialect)
    obj = RUN/(name+".o")
    (RUN/(name+".ll")).write_text(ll)
    run(BIN/"llc", "-O0", "-relocation-model=pic", "-filetype=obj", "-o", obj, text=ll)
    path = RUN/(name+".so")
    run("cc", "-shared", "-fPIC", "-Wl,-z,defs", "-Wl,-Bsymbolic-functions",
        "-Wl,--wrap=malloc,--wrap=free,--wrap=memrefCopy", "-o", path, obj,
        BUFFERS/"counter.c", ROOT/"trace.c", "-L"+str(LIB), "-Wl,-rpath,"+str(LIB),
        "-lmlir_c_runner_utils", "-lm")
    lib = ct.CDLL(str(path))
    native.fn(lib, "release", None, native.P)
    native.fn(lib, "owns", I, native.P)
    native.fn(lib, "reset_counts", None)
    native.fn(lib, "start_trace", None)
    native.fn(lib, "event", native.J, I, I)
    return lib


def events(lib):
    return [tuple(lib.event(i, j) for j in range(4)) for i in range(lib.end_trace())]


def wave(name, text):
    lib = compile_cpu(name, text, tensor=False)
    a = Input((5, 7), [100*i+j for i in range(5) for j in range(7)])
    native.fn(lib, "_mlir_ciface_wave", None, ct.POINTER(Mat))(a.desc)
    return a.storage[:35]


def product_case(name, text):
    lib = compile_cpu(name, text)
    call = native.fn(lib, "_mlir_ciface_product", None, *([ct.POINTER(Mat)]*3))
    for seed in range(3):
        rng = Random(seed)
        a = [rng.randint(-8, 8) if seed else 0 for _ in range(12)]
        b = [rng.randint(-5, 5) for _ in range(20)]
        x, y = Input((3,4), a), Input((4,5), b)
        expected = [2*(5 + sum(a[4*i+r]*b[5*r+j] for r in range(4)))
                    for i,j in product(range(3), range(5))]
        result = Mat()
        lib.reset_counts()
        lib.start_trace()
        call(result, x.desc, y.desc)
        trace = events(lib)
        assert native.take(lib, result, (3,5)) == expected
        x.unchanged()
        y.unchanged()
        lib.release(result.allocated)
        assert not lib.outstanding()
        if not seed:
            saved = trace
        assert saved == trace
    return saved


def check_pair(name, text):
    lib = compile_cpu(name, text, parallel=(name=="forall"))
    rng = Random(37)
    shapes = list(product([0,1,2], [0,1,2,5], [0,1,3]))
    shapes += [(3,4,5), (3,0,5), (4,2,6), (5,3,7)]
    for m,k,n in shapes:
        data = [[rng.randint(-5,5) for _ in range(size)] for size in (m*k,k*n,m*n,n)]
        for mask in range(16):
            native.one_case(lib, (m,k,n), data, mask)
    # A separate, dense 3x4 times 4x5 case. Keep C and Z alive across calls.
    inputs = [Input((m,n), list(range(m*n))) for m,n in [(3,4),(4,5),(3,5)]]
    inputs.append(Input((5,), list(range(5))))
    def call(both):
        lib.start_trace()
        y = native.invoke(lib, inputs, both)
        return y, len(events(lib))
    lib.reset_counts()
    pair, cb = call(True)
    ab = lib.allocated()
    other, cl = call(False)
    al = lib.allocated() - ab
    assert native.take(lib, pair.z, (3,5)) == native.take(lib, other, (3,5))
    for y in (pair.c, pair.z, other):
        lib.release(y.allocated)
    assert not lib.outstanding()
    return f"{name:9} {len(shapes)} x 16 OK   both {ab}/{cb}   last {al}/{cl}"

def custom(name, text):
    lib = compile_cpu(name, text, tool=RUN/"build/buffers/buffer-opt")
    simple = name == "add"
    shapes = [(3,5), (0,3), (3,0), (1,1), (5,7)] if simple else [(3,5)]
    call = native.fn(lib, "_mlir_ciface_" + ("point" if simple else "chain"),
                     None, ct.POINTER(Mat), ct.POINTER(Mat))
    for m,n in shapes:
        for gap in [False, True]:
            data = [i-7 for i in range(m*n)]
            x = Input((m,n), data, gap, native.F)
            result = Mat()
            call(result, x.desc)
            expected = [(v+1) if simple else (v+1)**2 for v in data]
            assert native.take(lib, result, (m,n), native.F) == expected
            x.unchanged()
            lib.release(result.allocated)
            assert not lib.outstanding()
    return f"{name}: {len(shapes)} shapes x 2 layouts, values OK, input intact"
