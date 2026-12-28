"""Reproduce chapters 38–44 with the pinned compiler, or read the saved trace."""
import argparse
from pathlib import Path
import os
import re
import subprocess

ROOT = Path(__file__).resolve().parent
RUN, RESULTS = ROOT / "runs", ROOT / "results"
TOOL = RUN / "buffer-opt"
ONE = "--one-shot-bufferize=bufferize-function-boundaries"
DENSE = ONE + " function-boundary-type-conversion=identity-layout-map"
TRACE = " test-analysis-only print-conflicts"
FREE = ["--buffer-deallocation-pipeline", "--convert-bufferization-to-memref"]
LOOPS = ["--convert-linalg-to-loops", "--expand-strided-metadata",
         "--lower-affine", "--canonicalize", "--cse"]
LOW = ["--convert-to-llvm", "--reconcile-unrealized-casts"]


def source(name):
    return (ROOT / "inputs" / (name + ".mlir")).read_text()


def run(*cmd, text=None, error=None):
    p = subprocess.run(cmd, cwd=ROOT, text=True, input=text, capture_output=True)
    if error:
        assert p.returncode > 0 and error in p.stderr, (cmd, p.stderr)
        return next(l.split("error: ")[-1].rstrip() for l in p.stderr.splitlines()
                    if error in l)
    if p.returncode:
        raise RuntimeError(f"{cmd}\n{p.stderr}")
    return p.stdout


def opt(ir, *flags):
    return run(BIN / "mlir-opt", "--verify-each", *flags, text=ir)


def translate(ir, error=None):
    return run(BIN / "mlir-translate", "--mlir-to-llvmir", text=ir, error=error)


def conflicts(text):
    # Conflict ids reflect visitation order. The roles and operand numbers matter.
    seen = {}
    def label(m):
        return seen.setdefault(m[0], f"{m[1]}_{len(seen)}[")
    return re.sub(r"([CW])_\d+\[", label, text)


def copies(body):
    return body.count("memref.alloc("), body.count("memref.copy ")


def part(text, name):
    return text.split("func.func @" + name + "(")[1].split("\n  }")[0]


def decisions():
    rows = ["write  old  update   alloc copy"]
    for writable in (True,False):
        for old in (False,True):
            for update in ("partial","fill"):
                ir = source("witness").replace("= true", "= " + str(writable).lower())
                if update == "fill":
                    ir = ir.replace("tensor.insert %v into %x[%i] : tensor<4xi32>",
                                    "linalg.fill ins(%v : i32) outs(%x : tensor<4xi32>) -> tensor<4xi32>")
                if old:
                    ir = ir.replace("-> tensor<4xi32> {", "-> (tensor<4xi32>, i32) {")
                    ir = ir.replace("return %y : tensor<4xi32>",
                        "%p = tensor.extract %x[%i] : tensor<4xi32>\n  return %y, %p : tensor<4xi32>, i32")
                ir2 = opt(ir,DENSE)
                a,c = copies(ir2)
                assert a == int(old or not writable) and c == int(a and update=="partial")
                rows.append(f"{str(writable):6} {str(old):5} {update:7} {a}     {c}")
                (RUN / f"{update}-{writable}-{old}.mlir").write_text(ir2)
    return "\n".join(rows)


def emit(name, dialect):
    """The DSO is instrumented. The AOT client and the JIT use the normal allocator."""
    ll = translate(dialect)
    (RUN / (name + ".ll")).write_text(ll)
    obj = RUN / (name + ".o")
    run(BIN / "llc", "-O0", "-relocation-model=pic", "-filetype=obj", "-o", obj, text=ll)
    run("cc","-shared","-fPIC","-Wl,-z,defs","-Wl,-Bsymbolic-functions",
        "-Wl,--wrap=malloc,--wrap=free", "-o", RUN / (name+".so"),
        obj,"counter.c",*LIBS,"-lm")
    return ll


def model_examples(out):
    import native
    inp = source("add")
    out["missing.txt"] = run(TOOL,"--no-model",DENSE,text=inp,error="op was not bufferized")
    partial = run(TOOL,"--no-model",DENSE+" allow-unknown-ops",text=inp)
    assert "my.add_one" in partial and "bufferization.to_tensor" in partial
    out["unknown.mlir"] = partial
    rows = ["order        fork: alloc/copy after One-Shot, then after ownership"]
    for h in ("top-down","bottom-up"):
        flag = DENSE + " analysis-heuristic=" + h
        before = run(TOOL,flag,text=inp)
        out[h+".mlir"] = before
        out[h+"-trace.mlir"] = conflicts(run(TOOL,flag+TRACE,text=inp))
        assert copies(part(before,"step")) == (0,0)
        assert copies(part(before,"witness")) == (1,1)
        after = opt(before,*FREE)
        out[h+"-owned.mlir"] = after
        one, own = copies(part(before,"fork")), copies(part(after,"fork"))
        delta = int(h=="bottom-up")
        assert (one,own) == ((1,delta),(2,delta+1))
        rows.append(f"{h:12} {one} -> {own}")
        emit(h,opt(after,*LOOPS,"--convert-scf-to-cf","--llvm-request-c-wrappers",*LOW))
    out["choices.txt"] = "\n".join([*rows,*native.models()])


def small_examples(out):
    import native
    out["decisions.txt"] = decisions()
    for start in (4,0):
        window = source("windows").replace("%x[4]", f"%x[{start}]")
        out[f"window-{start}.mlir"] = opt(window,DENSE)
        out[f"window-{start}-trace.mlir"] = conflicts(opt(window,DENSE+TRACE))
        assert copies(out[f"window-{start}.mlir"]) == (1,2)
    views = opt(source("views"),"--expand-strided-metadata","--lower-affine",*LOW)
    out["views.mlir"] = views
    out["views.ll"] = emit("views", views)
    out["positions.txt"] = "\n".join(native.views())

    before = source("owner")
    out["responsibility.mlir"] = opt(before,"--ownership-based-buffer-deallocation")
    after = opt(before,*FREE)
    out["release.mlir"] = after
    emit("owner",opt(after,*LOOPS,"--convert-scf-to-cf","--llvm-request-c-wrappers",*LOW))
    out["lifetime.txt"] = "\n".join(native.ownership())

    cf = opt(source("scalar"),"--arith-expand","--convert-scf-to-cf")
    out["scalar-cf.mlir"] = cf
    out["scalar.ll"] = emit("scalar",opt(cf,*LOW))
    # Keep pointer width fixed. Change index lowering consistently across passes.
    layout = 'module attributes {llvm.data_layout = "e-p:64:64-i64:64-n8:16:32:64-S128"} {\n'
    i32 = opt(layout+source("scalar")+"}","--arith-expand","--convert-scf-to-cf",
              "--convert-func-to-llvm=index-bitwidth=32","--convert-arith-to-llvm=index-bitwidth=32",
              "--convert-cf-to-llvm=index-bitwidth=32","--reconcile-unrealized-casts")
    out["narrow.ll"] = translate(i32)
    assert "i32 @width(i32 " in out["narrow.ll"] and "i64 @width(i64 " in out["scalar.ll"]
    expanded = opt(source("math"),"--convert-complex-to-standard")
    out["expanded.mlir"] = expanded
    math_ir = opt(expanded,"--convert-math-to-llvm","--convert-math-to-libm",*LOW)
    out["math.ll"] = emit("math",math_ir)
    out["numbers.txt"] = "\n".join(native.arithmetic())
    partial = opt(cf,"--convert-func-to-llvm","--convert-cf-to-llvm")
    missing = translate(partial,error="not found for custom op")
    bridge = translate(source("bridge"),error="LLVM Translation failed")
    out["translation.txt"] = missing+"\n"+bridge


def baseline(out):
    import native
    # The two functions from chapter 37 stay unchanged. The third calls @both.
    main = (ROOT.parent/"structured/results/structured.mlir").read_text()
    body, end, tail = main.rpartition("}")
    assert end and not tail.strip()
    module = body + source("probe") + "}\n"
    out["analysis.mlir"] = conflicts(opt(module,ONE+TRACE))
    buf = opt(module,ONE)
    out["buffers.mlir"] = buf
    assert copies(part(buf,"last")) == (1,1) and copies(part(buf,"both")) == (2,2)
    owned = opt(buf,*FREE)
    out["owned.mlir"] = owned
    loops = opt(owned,*LOOPS)
    out["loops.mlir"] = loops
    for name in ("last","both"):
        section = part(loops,name)
        assert section.count("cf.assert") == 4 and section.count("scf.for") == 5
        assert section.rindex("cf.assert") < section.index("memref.copy")
    cfg = opt(loops,"--convert-scf-to-cf")
    out["cfg.mlir"] = cfg
    dialect = opt(cfg,"--llvm-request-c-wrappers",*LOW)
    out["llvm.mlir"] = dialect
    out["base.ll"] = emit("base",dialect)
    out["calls.txt"] = "\n".join(native.baseline())
    link = ["cc","-std=c11","client.c",RUN/"base.o","-o",RUN/"client"]
    run(*link,error="memrefCopy")
    run(*link,*LIBS)
    aot = run(RUN/"client").strip()
    jit = run(BIN/"mlir-runner","-e","probe","-entry-point-result=i32",
              "-shared-libs="+str(LIB/"libmlir_c_runner_utils.so"),text=dialect).strip()
    assert aot == "C[1,2]=15 Z[1,2]=19 probe=46" and jit=="46"
    out["entry.txt"] = f"without C runner library: unresolved memrefCopy\nAOT {aot}\nJIT probe={jit}"
    variants(out,main)


def variants(out,main):
    import native
    # Change one decision at a time, with no additional @probe function.
    start = main.index("    %5 = linalg.generic")
    end = main.index("    return %4, %5")
    separate = main[:start] + source("separate") + main[end:]
    writable = main.replace("bufferization.writable = false","bufferization.writable = true")
    rows = ["alloc/copy after One-Shot, then after ownership"]
    for name,ir in (("separate",separate),("scratch",writable)):
        (RUN/(name+"-input.mlir")).write_text(ir)
        before = opt(ir,ONE)
        after = opt(before,*FREE)
        out[name+".mlir"], out[name+"-owned.mlir"] = before,after
        for fun in ("both","last"):
            rows.append(f"{name} {fun} {copies(part(before,fun))} -> {copies(part(after,fun))}")
        emit(name,opt(after,*LOOPS,"--convert-scf-to-cf","--llvm-request-c-wrappers",*LOW))
    out["variants.txt"] = "\n".join([*rows,*native.variants()])


def verify():
    out = {}
    small_examples(out)
    model_examples(out)
    baseline(out)
    return {k: "\n".join(s.rstrip() for s in v.strip().splitlines())+"\n"
            for k,v in out.items()}


def read():
    # Inspect the archived decisions without importing any native code.
    def get(f):
        return (RESULTS/f).read_text()
    ir = get("buffers.mlir")
    for name,expected in [("last",(1,1)),("both",(2,2))]:
        actual = copies(part(ir,name))
        assert actual == expected
        print(f"{name}: alloc {actual[0]}, copy {actual[1]}")
    print(get("positions.txt")+get("choices.txt")+get("entry.txt"),end="")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build",action="store_true")
    ap.add_argument("--compare",action="store_true")
    args = ap.parse_args()
    if not __debug__:
        ap.error("Run without -O")
    if args.build:
        if "LLVM" not in os.environ:
            ap.error("Set LLVM to the LLVM/MLIR 20.1.8 build directory")
        build = Path(os.environ["LLVM"]).resolve()
        BIN, LIB = build/"bin", build/"lib"
        LIBS = ["-L"+str(LIB),"-Wl,-rpath,"+str(LIB),"-lmlir_c_runner_utils"]
        subprocess.run(["cmake","-S",ROOT,"-B",RUN,"-G","Ninja",
                        "-DMLIR_DIR="+str(LIB/"cmake/mlir"),"-DCMAKE_BUILD_TYPE=Release"],check=True)
        subprocess.run(["cmake","--build",RUN,"--target","buffer-opt","--parallel","2"],check=True)
        obs = RUN/"observed"
        obs.mkdir(exist_ok=True)
        files = verify()
        for name,text in files.items():
            (obs/name).write_text(text)
        print(files["calls.txt"],files["entry.txt"],sep="")
        if args.compare:
            if set(files) != {p.name for p in RESULTS.iterdir() if p.is_file()}:
                raise SystemExit("different record list")
            for name,text in files.items():
                if text != (RESULTS/name).read_text():
                    raise SystemExit(f"changed record: {name}")
            print(len(files),"records match")
    elif args.compare:
        ap.error("--compare needs --build")
    else:
        read()
