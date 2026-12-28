"""Read the traces, or reproduce chapters 45–50 on Linux x86-64."""
import argparse
from pathlib import Path
import os
import shutil
import subprocess
import sys
from split import SOURCE, separate

ROOT = Path(__file__).resolve().parent
RUN, RESULTS = ROOT/"runs", ROOT/"results"
BUILD, OBS = RUN/"build", RUN/"observed"


def input_ir(name):
    return (ROOT/"inputs"/(name+".mlir")).read_text()


def schedule(name, source, custom=False, error=None, edit=None, label=None):
    script = ROOT/"schedules"/(name+".mlir")
    if edit:
        before, after = edit
        text = script.read_text()
        assert text.count(before) == 1
        script = RUN/(label+".mlir")
        script.write_text(text.replace(before, after))
    dest = RUN/((label or name)+"-output.mlir")
    tool = BUILD/"schedule-opt" if custom else rt.BIN/"mlir-opt"
    call = subprocess.run([tool, "--transform-preload-library=transform-library-paths="+str(script),
                           "--transform-interpreter", "--verify-each", "--canonicalize", "--cse",
                           "-o", dest], input=source, capture_output=True, text=True)
    if error:
        assert call.returncode > 0 and error in call.stderr, call.stderr
        return error
    if call.returncode != 0:
        raise RuntimeError(call.stderr)
    if name == "handles":
        assert "linalg.generic" in call.stdout + call.stderr
    return dest.read_text()


def dependence(out):
    band = input_ir("band")
    rt.opt(band)
    msg = "operand cannot be used as a symbol"
    bad = subprocess.run([rt.BIN/"mlir-opt"], input=band.replace("= #start(%i)", "= %i"),
                         text=True, capture_output=True)
    assert bad.returncode > 0 and msg in bad.stderr
    answers = [f"bare %i as lower bound: {msg}"]
    for name, answer in [("wave","HasDependence [1,1] [-1,-1]"),
                         ("step","HasDependence [1,1]"), ("scale","Failure")]:
        result = rt.run(BUILD/"deps", ROOT/"inputs"/(name+".mlir"))
        assert result.splitlines()[0].endswith(": "+answer)
        answers.append(name+"\n"+result.strip())
    fixed = RUN/"constant-step.mlir"
    fixed.write_text(input_ir("step").replace("= %start to 8", "= 1 to 8"))
    result = rt.run(BUILD/"deps", fixed)
    assert result.count("NoDependence") == 2
    answers.append("constant start 1\n"+result.strip())
    out["dependence.txt"] = "\n".join(answers)+"\n"
    # A different check: for every legal start, the write indices and read
    # indices of skip are disjoint. No symbolic analysis is used here.
    for start in range(1,9):
        writes = set(range(start,8,2))
        assert not (writes & {i-1 for i in writes})
    src = input_ir("wave")
    expected = [100*i+j for i in range(5) for j in range(7)]
    for i in range(1,5):
        for j in range(6):
            expected[7*i+j] = expected[7*(i-1)+j+1]+1
    rows = []
    def verify(name, text, bad=False):
        got = rt.wave(name, text)
        diff = [divmod(p,7) for p,(a,b) in enumerate(zip(got, expected)) if a != b]
        assert diff == ([(2,2),(3,1),(4,0),(4,2)] if bad else [])
        assert got[16] == (104 if bad else 6)
        rows.append(f"{name:<12} A[2,2]={got[16]}   differing cells: {diff}")
    verify("row", src)
    for h,w in [(1,3), (2,6), (2,3)]:
        tile = rt.opt(src, f"--affine-loop-tile=tile-sizes={h},{w}")
        assert tile.count("affine.for") == 4
        if (h,w)==(2,3):
            out["wave-23.mlir"] = tile
        verify(f"tile-{h}x{w}", tile, (h,w)==(2,3))
    verify("right-first", input_ir("right-first"))
    out["wave.txt"] = "\n".join(rows)+"\n"


def producers(out):
    proc = subprocess.run([BUILD/"slice", ROOT/"inputs/slice.mlir"], capture_output=True,
                          text=True, check=True)
    assert proc.stderr.splitlines() == ["column stride 1: tiled", "column stride 2: refused"]
    assert proc.stdout.count("linalg.matmul") == 2
    out["slices.mlir"] = proc.stdout
    inline = rt.opt(input_ir("compose"), "--linalg-fuse-elementwise-ops", "--canonicalize")
    assert inline.count("linalg.generic") == 1 and "arith.addi" in inline and "arith.muli" in inline
    out["inline.mlir"] = inline
    # The Transform path is independent of the Tensor helper tested above.
    # Observe both requests on the same data, even if the verifier accepts both.
    src = input_ir("slice")
    fused = schedule("stride", src)
    out["stride.mlir"] = fused
    lines = [proc.stderr.strip(), "element [0,1] in adjacent and strided slices:"]
    for label, text, expected in [("original", src, (2, 3)), ("helper", proc.stdout, (2, 3)),
                                  ("transform", fused, (2, 2))]:
        module = rt.opt(text).rstrip()
        assert module.endswith("}")
        body = module[:-1] + input_ir("read-slice") + "}"
        lib = rt.compile_cpu("slice-"+label, body)
        read = rt.native.fn(lib, "_mlir_ciface_read_slice", rt.I, rt.I)
        pair = read(0), read(1)
        # Reproduce the non-unit-stride discrepancy on this pinned build.
        assert pair == expected, (label, pair)
        lines.append(f"{label}: {pair}")
    for name in ["add","chain"]:
        ir = schedule(name, input_ir(name), custom=True)
        assert ir.count("my.add_one") == 1 and ir.index("my.add_one") > ir.rindex("scf.for")
        out[name+".mlir"] = ir
        lines.append(rt.custom(name, ir))
    par = rt.compile_cpu("sum", input_ir("sum"), tensor=False)
    assert par._mlir_ciface_sum() == 11
    lines.append("scf.parallel serial lowering: 5+0+1+2+3 = 11")
    out["local.txt"] = "\n".join(lines)+"\n"


def control(out, source, micro):
    log = []
    twin = RUN/"twins.mlir"
    capture = subprocess.run([rt.BIN/"mlir-opt", ROOT/"inputs/twins.mlir",
        "--transform-preload-library=transform-library-paths="+str(ROOT/"schedules/track.mlir"),
        "--transform-interpreter", "-o", twin], stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True, check=True).stdout
    names = [x.split()[0] for x in capture.splitlines() if " = arith.addi" in x]
    assert names == ["%0", "%1", "%0", "%0"] and "return %0, %0" in twin.read_text()
    out["track.txt"] = capture + twin.read_text()

    def reject(label, name, subject, why, edit=None, custom=True):
        r = schedule(name, subject, custom=custom, error=why, edit=edit, label=label)
        log.append(f"{label}: {r}")
    reject("group", "product", source, "requires exactly one containing_op handle (got 2)", custom=False)
    reject("through-init", "each", source, "could not find next producer to fuse into container", custom=False)
    reject("two-maps", "strict", source, "expected exactly one target")
    reject("none", "strict", input_ir("add"), "expected exactly one target")
    reject("bad-size", "strict", micro, "expected positive tiles", ("[2, 3]","[0, 3]"))
    schedule("handles", micro)
    log.append("local: printed linalg.generic")
    stale = "uses a handle invalidated by a previously executed transform op"
    for handle in ["consumer", "alias", "child"]:
        reject(handle, "handles", micro, stale, ("print %local", "print %"+handle), False)
    reject("propagate", "suppress", micro, "expected positive tiles and a supported integer map",
           ("failures(suppress)", "failures(propagate)"))
    reject("failed-target", "suppress", micro, stale,
           ("      transform.yield", '      %q = transform.structured.match ops{["arith.muli"]} in %p'
            ' : (!transform.any_op) -> !transform.any_op\n      transform.yield'))
    for name in ["suppress","retry"]:
        reject("invalid-in-"+name, name, micro, stale,
               ("%p = transform", '%q = transform.structured.match ops{["arith.muli"]} in %consumer'
                ' : (!transform.any_op) -> !transform.any_op\n      %p = transform'))
    out["diagnostics.txt"] = "\n".join(log)+"\n"


def measure(out):
    src, micro = SOURCE.read_text(), input_ir("product")
    control(out, src, micro)
    # All three schedules start with exactly the same two functions.
    direct = rt.run(BUILD/"schedule-opt", "--course-direct", "--canonicalize", "--cse",
                    "--verify-each", text=src)
    maps = schedule("maps", src, custom=True)
    tile = schedule("tile", src)
    assert direct == maps == tile and tile.count("scf.for ") == 4
    out["tile.mlir"] = tile
    out["separate.mlir"] = separate()
    each = schedule("each", separate())
    assert each.count("linalg.matmul") == 3
    out["each.mlir"] = each
    workers = schedule("forall", src)
    assert workers.count("tensor.parallel_insert_slice") == 2
    out["forall.mlir"] = workers
    rows = ["direct == tile == maps after canonicalize and cse",
            "shapes x layout masks       malloc / memrefCopy on 3x4x5"]
    for name, text in [("base", src), ("direct", direct), ("tile",tile), ("maps",maps),
                       ("separate",separate()), ("each",each), ("forall",workers)]:
        rows.append(rt.check_pair(name, text))
    out["calls.txt"] = "\n".join(rows)+"\n"
    out["each-buf.mlir"] = (RUN/"each-buf.mlir").read_text()
    out["workers-buf.mlir"] = rt.opt(workers, rt.ONE)
    observed = []
    for name in ["stock", "product", "strict", "suppress", "retry"]:
        text = micro if name == "stock" else schedule(name, micro, custom=(name!="product"))
        if name != "stock":
            out[name+".mlir"] = text
        if name == "suppress":
            assert text == out["strict.mlir"]
        if name == "retry":
            assert text != out["strict.mlir"]
            assert text == schedule("strict", micro, custom=True, label="fallback",
                                    edit=("[2, 3]","[1, 5]"))
        trace = rt.product_case(name, text)
        if name == "product":
            assert trace == [(0,2,3,1),(3,2,2,1),(10,1,3,1),(13,1,2,1)]
            out["product-buf.mlir"] = (RUN/"product-buf.mlir").read_text()
        else:
            assert not trace
        observed.append(f"{name}: 3 x 15 OK, memrefCopy per call {len(trace)}")
        observed.extend(f"  offset={i} size={m}x{n} all five={bool(f)}" for i,m,n,f in trace)
    out["copies.txt"] = "\n".join(observed)+"\n"


def rebuild():
    cmake = ["cmake", "-S", ROOT, "-B", BUILD, "-G", "Ninja",
             "-DMLIR_DIR="+str(rt.LIB/"cmake/mlir"), "-DLLVM_DIR="+str(rt.LIB/"cmake/llvm")]
    if not (BUILD/"CMakeCache.txt").exists() and shutil.which("clang++") and shutil.which("clang"):
        cmake.extend(["-DCMAKE_C_COMPILER=clang", "-DCMAKE_CXX_COMPILER=clang++"])
    subprocess.run(cmake, check=True)
    subprocess.run(["cmake","--build",BUILD,"--target","deps","slice","schedule-opt","buffer-opt",
                    "--parallel","2"],check=True)
    out = {}
    OBS.mkdir(parents=True, exist_ok=True)
    dependence(out)
    producers(out)
    measure(out)
    # Keep one final newline in all archived files, including printer output.
    out = {name: text.rstrip()+"\n" for name, text in out.items()}
    for name, text in out.items():
        (OBS/name).write_text(text)
    return out


def read():
    for name in ["dependence","wave","local","diagnostics","calls","copies"]:
        print((RESULTS/(name+".txt")).read_text(), end="")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build", action="store_true")
    p.add_argument("--compare", action="store_true")
    args = p.parse_args()
    if args.build:
        if "LLVM" not in os.environ or not __debug__:
            p.error("set LLVM to the 20.1.8 build directory and run without -O")
        import runtime as rt
        traces = rebuild()
        print(traces["wave.txt"]+traces["calls.txt"]+traces["copies.txt"],end="")
        if args.compare:
            files = {p.name:p.read_text() for p in RESULTS.iterdir() if p.is_file()}
            if traces != files:
                sys.exit("changed records: "+", ".join(sorted(
                    f for f in set(traces)|set(files) if traces.get(f)!=files.get(f))))
            print(len(files),"records match")
    elif args.compare:
        p.error("--compare requires --build")
    else:
        read()
