"""Reproduce the Vector chapters with one LLVM/MLIR 20.1.8 toolchain."""
import argparse
import ctypes as ct
from itertools import product
import os
from pathlib import Path
from random import Random
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
RUN, ARCHIVE = ROOT/"runs", ROOT/"results"
BUFFERS = ROOT.parent/"buffers"
sys.path.insert(0, str(BUFFERS))
import native

TARGET = ["-mtriple=x86_64-pc-linux-gnu", "-mcpu=x86-64"]
STAGES = ["--lower-vector-mask", "--convert-vector-to-scf", "--convert-vector-to-llvm",
          "--expand-strided-metadata", "--lower-affine", "--convert-scf-to-cf",
          "--convert-to-llvm", "--reconcile-unrealized-casts"]
saved = {}


def run(*cmd, source=None):
    return subprocess.run(cmd, input=source, check=True, stdout=subprocess.PIPE, text=True,
                          cwd=RUN).stdout


def keep(name, text):
    saved[name] = "\n".join(line.rstrip() for line in text.rstrip().splitlines())+"\n"
    (RUN/name).write_text(text)
    return text


def read(name):
    return (ROOT/"inputs"/(name+".mlir")).read_text()


def transform(text, *steps):
    return run("mlir-opt", "--verify-each", *steps, source=text)


def schedule(text, name):
    script = ROOT/"schedules"/(name+".mlir")
    return transform(text, "--transform-preload-library=transform-library-paths="+str(script),
                     "--transform-interpreter", "--canonicalize", "--cse")


def translate(text):
    return run("mlir-translate", "--mlir-to-llvmir", source=text)


def codegen(ir, *extra):
    return run("llc", "-O3", *TARGET, *extra, "-relocation-model=pic", "-o", "-", source=ir)


def library(name, ir, track=False):
    """Use a separate path per program. Build the object from the recorded assembly."""
    (RUN/(name+".ll")).write_text(ir)
    asm = codegen(ir)
    (RUN/(name+".s")).write_text(asm)
    link = ["cc", "-fPIC", "-shared", "-Wl,-z,defs", "-Wl,-Bsymbolic-functions",
            name+".s", "-o", name+".so"]
    if track:
        libdir = Path(os.environ["LLVM"]).resolve()/"lib"
        link.extend([BUFFERS/"counter.c", "-Wl,--wrap=malloc,--wrap=free",
                     "-L"+str(libdir), "-Wl,-rpath,"+str(libdir), "-lmlir_c_runner_utils"])
    run(*link, "-lm")
    lib = ct.CDLL(str(RUN/(name+".so")))
    if track:
        native.fn(lib, "release", None, native.P)
        native.fn(lib, "owns", native.I, native.P)
        native.fn(lib, "reset_counts", None)
    return lib


def windows():
    layout = translate(transform(schedule(read("shape"), "shape"), *STAGES))
    assert "[2 x <3 x i32>]" in layout and "[3 x <2 x i32>]" in layout
    keep("shape.ll", layout)
    window = read("window")
    bad = window.replace("vector<2x3xi1>", "vector<3x2xi1>")
    fail = subprocess.run(["mlir-opt"], input=bad, text=True, capture_output=True)
    assert fail.returncode > 0 and "vector<2x3xi1>" in fail.stderr and "%gate" in fail.stderr
    t = keep("transfer.mlir", schedule(window, "transfer"))
    assert "vector.transpose" in t
    lib = library("window", translate(transform(schedule(t, "shape"), *STAGES)))
    sizes = [(3,5),(2,3),(3,),(3,2),(3,5)]
    data = [10*i+j for i,j in product(range(3),range(5))]
    # Guard both sides of each logical, unit-stride array.
    blocks = []
    for shape, count in zip(sizes, [15,6,3,6,15]):
        mem = (native.I * (count+8))(*([-99]*(count+8)))
        ptr = ct.addressof(mem)+16
        cls = native.Mat if len(shape)==2 else native.Vec
        strides = (shape[1],1) if len(shape)==2 else (1,)
        blocks.append((mem, cls(ptr, ptr, 0, shape, strides)))
    blocks[0][0][4:19] = data
    call = native.fn(lib, "_mlir_ciface_window", None,
                     *(ct.POINTER(type(d)) for _,d in blocks))
    call(*(d for _,d in blocks))
    values = [m[4:-4] for m,_ in blocks]
    assert all(m[:4]+m[-4:] == [-99]*8 for m,_ in blocks)
    assert values == [data, [23,24,-1,-1,-1,-1], [23,24,-1],
                      [11,-1,12,-1,-1,-1], [-99]*13+[24,25]], values
    lines = ["wrong %gate: "+fail.stderr.split("error: ")[1].splitlines()[0]]
    for label, v in zip(["input","tile","row","turn","patch"],values):
        lines.append(f"{label}: {v}")
    keep("windows.txt", "\n".join(lines))


def lower_rows(name, buf):
    # Change one attribute in these two known fixtures, retaining all masks.
    # Let VectorToSCF check the row before it becomes a non-vector dimension.
    masked = transform(buf, "--lower-vector-mask")
    passes = ("--convert-vector-to-scf", "--canonicalize", "--cse")
    if name == "outerproduct":
        keep("fixed-rows.mlir", transform(masked, *passes))
    flag = "in_bounds = [true, true]"
    lines = [s for s in masked.splitlines() if flag in s]
    assert len(lines) == 12 and all("vector.transfer_" in s and "[%c0, %c0]" in s for s in lines)
    checked = masked.replace(flag, "in_bounds = [false, true]")
    (RUN/(name+"-checked.mlir")).write_text(checked)
    scf = transform(checked, *passes)
    assert scf.count("arith.cmpi sgt") >= 12
    return scf


def matmul():
    # Contrast the specialized Dot pattern with the masked reduction fallback.
    full = keep("full.mlir", schedule(read("full"), "dot"))
    assert full.count("vector.reduction") == 6 and "vector.transpose" in full
    assert full.count("arith.addi") == 1 and "vector.mask" not in full
    start = (ROOT.parent/"scheduling/results/tile.mlir").read_text()
    blocks = keep("blocks.mlir", schedule(start, "blocks"))
    assert blocks.count("vector.multi_reduction") == 2
    # First try a different pass order on the SAME input.
    early_fold = keep("early.mlir", schedule(blocks, "fold"))
    early = schedule(early_fold, "outerproduct")
    assert "vector.outerproduct" not in early and early.count("vector.reduction") == 12
    operands = keep("operands.mlir", transform(blocks, "--lower-vector-mask"))
    folded = keep("contract.mlir", schedule(operands, "fold"))
    assert folded.count("vector.contract") == 2
    rows = ["fold before lowering transfer masks: 0 outer products, 12 reductions"]
    for name in ("outerproduct", "dot"):
        target = keep(name+".mlir", schedule(folded, name))
        assert "vector.contract" not in target
        op, count = ("vector.outerproduct",8) if name=="outerproduct" else ("vector.reduction",12)
        assert target.count(op) == count
        simple = schedule(target, "shape")
        if name=="outerproduct":
            keep("rows.mlir", simple)
        buf = transform(simple, "--one-shot-bufferize=bufferize-function-boundaries",
                        "--buffer-deallocation-pipeline", "--convert-bufferization-to-memref",
                        "--convert-linalg-to-loops", "--expand-strided-metadata")
        scf = lower_rows(name, buf)
        (RUN/(name+"-scf.mlir")).write_text(scf)
        llvm = transform(scf, "--convert-vector-to-llvm", "--lower-affine", "--canonicalize",
                         "--cse", "--convert-scf-to-cf", "--llvm-request-c-wrappers",
                         "--convert-to-llvm", "--reconcile-unrealized-casts")
        (RUN/(name+"-llvm.mlir")).write_text(llvm)
        ir = translate(llvm)
        if name=="outerproduct":
            keep("strides.mlir", scf)
        else:
            keep("dot.ll", ir)
        lib = library(name, ir, track=True)
        rng = Random(37)
        shapes = list(product([0,1,2], [0,1,2,5], [0,1,3]))
        shapes += [(3,4,5), (3,0,5), (4,2,6), (5,3,7)]
        for m,k,n in shapes:
            values = [[rng.randint(-5,5) for _ in range(size)] for size in (m*k,k*n,m*n,n)]
            for mask in range(16):
                native.one_case(lib, (m,k,n), values, mask)
        rows.append(f"{name}: {count} {op} across both functions, {len(shapes)} shapes x 16 layouts OK")
    keep("matrix.txt", "\n".join(rows))


def rounding():
    ll = keep("round.ll", translate(transform(read("round"), *STAGES)))
    assert "call float @llvm.vector.reduce.fadd" in ll and "call float @llvm.fma" in ll
    lib = library("round", ll)
    keep("round.s", (RUN/"round.s").read_text())
    f = native.F
    v = native.Input((4,), [2**24, 1, -2**24, 3], dtype=f)
    sums = [native.fn(lib, "_mlir_ciface_"+k, f, ct.POINTER(native.Vec))(v.desc)
            for k in ["sum","pair"]]
    diff = [native.fn(lib, "_mlir_ciface_"+k, f, f,f,f)(1+2**-13,1-2**-13,-1)
            for k in ["separate","single"]]
    assert sums == [3.,4.] and diff == [0.,-2**-26], (sums,diff)
    keep("round.txt", f"sequential, paired: {sums}\nmul then add, fma: {diff}")

def lines():
    scalar = keep("loop.mlir", transform(read("map"), "--convert-linalg-to-loops",
                                         "--canonicalize", "--cse"))
    masked = keep("masked.mlir", schedule(read("map"), "line"))
    remarks = []
    for label, body in [("scalar",scalar), ("auto",scalar), ("masked",masked), ("split",read("split"))]:
        dialect = transform(body, *STAGES)
        if label=="masked":
            keep("masked-llvm.mlir", dialect)
        before = translate(dialect)
        if label=="auto":
            assert before==saved["scalar-in.ll"]
        else:
            keep(label+"-in.ll", before)
        enable = "false" if label=="scalar" else "true"
        cmd = ["opt", "-S", "-passes=default<O3>", *TARGET, "-vectorize-slp=false",
               "-vectorize-loops="+enable, "-pass-remarks=loop-vectorize", "-o", "-"]
        out = subprocess.run(cmd, input=before, text=True, capture_output=True, check=True)
        remarks.append(label+": "+(out.stderr.strip() or "(no vectorization remark)"))
        ir = keep(label+".ll", out.stdout)
        library(label, ir)
        asm = keep(label+".s", (RUN/(label+".s")).read_text())
        wrapper = asm.split("_mlir_ciface_elementwise:", 1)[1].split(".Lfunc_end", 1)[0]
        if label=="scalar":
            assert "addss" in wrapper and "addps" not in wrapper and "<4 x float>" not in ir
        else:
            assert "addps" in wrapper
        if label=="auto":
            assert "vectorization width: 4" in out.stderr and "vector.body" in ir
        if label=="masked":
            assert "llvm.masked.load" in before and "movmskps" in wrapper
            extra = keep("vl.s", codegen(ir, "-mattr=+avx512f,+avx512vl"))
            assert "{%k" in extra   # Static comparison only.
    keep("remarks.txt", "\n".join(remarks))
    run("cc", "-std=c11", "-O2", ROOT/"line.c", "-ldl", "-o", "line")
    keep("tails.txt", run("./line"))


def build(compare, bench):
    if not __debug__ or not os.getenv("LLVM"):
        sys.exit("Set LLVM and run Python without -O. See README.md.")
    RUN.mkdir(exist_ok=True)
    for tool in ("mlir-opt","mlir-translate","opt","llc"):
        if not shutil.which(tool) or "20.1.8" not in run(tool, "--version"):
            sys.exit("Expected LLVM/MLIR 20.1.8 in PATH: "+tool)
    windows()
    rounding()
    matmul()
    lines()
    if compare:
        old = {p.name:p.read_text() for p in ARCHIVE.iterdir() if p.is_file()}
        diff = [key for key in old.keys()|saved.keys() if old.get(key)!=saved.get(key)]
        if diff:
            sys.exit("Check the new files in runs/: "+", ".join(sorted(diff)))
        print(len(saved), "records match")
    summary(saved)
    if bench:
        core = min(os.sched_getaffinity(0))
        raw = run("taskset", "-c", str(core), "./line", "time")
        (RUN/"samples.txt").write_text(raw)
        print(run(sys.executable, ROOT/"medians.py", RUN/"samples.txt"), end="")


def summary(records):
    for name in ("windows","matrix","round","tails","remarks"):
        print(records[name+".txt"],end="")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build",action="store_true")
    parser.add_argument("--compare",action="store_true")
    parser.add_argument("--bench",action="store_true")
    args=parser.parse_args()
    if args.build:
        build(args.compare,args.bench)
    elif args.compare or args.bench:
        parser.error("use --build with --compare or --bench")
    else:
        summary({p.name:p.read_text() for p in ARCHIVE.glob("*.txt")})
