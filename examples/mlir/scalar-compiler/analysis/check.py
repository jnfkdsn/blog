"""MLIR 22–26. Build with --build, add --compare to compare printed records."""
import argparse
import ctypes as ct
import os
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BUILD = ROOT / "runs" / "analysis"
OUT = BUILD / "observed"
REF = HERE / "results"
sys.path.insert(0, str(ROOT.parent / "ir-construction"))
import run as cpu

cpu.RUN = cpu.OUT = OUT
I = ct.c_int32
X = ct.c_int64  # index on the tested x86-64 target
values = (-2**31, -5, -4, -1, 0, 7, 20, 98, 99, 100, 120, 2**31-1)
count = 0
trace = []


def read(name, old=False):
    return ((ROOT / "dialect" if old else HERE) / "inputs" / (name + ".mlir")).read_text()


def save(name, text):
    (OUT / name).write_text(text.strip() + "\n")


def opt(text, *args, stock=False):
    p = subprocess.run([BIN / "mlir-opt" if stock else BUILD / "course-opt",
                        "--mlir-disable-threading", "--verify-each", *args],
                       input=text, capture_output=True, text=True, timeout=60)
    if p.returncode:
        raise RuntimeError(p.stderr[:1500])
    return p.stdout, p.stderr


def compile_ir(name, text):
    ir = opt(text, "--my-expand")[0]
    assert "my." not in ir
    return cpu.compile_cpu(BIN, name, ir, keep_cf=False)


def check(lib, name, args, expected, events=(), types=None):
    global count
    answer = cpu.observe(lib, name, *args, types=types)
    assert answer == (expected, list(events)), (name, args, answer, expected, events)
    count += 1
    return answer


def decide(name, src, expected, *args, log=False):
    after, report = opt(src, *args, "--course-solve", "--course-replace")
    outcomes = re.findall(r"^(\w+) final .* (proved|keep)$", report, re.M)
    assert len(outcomes) == src.count("arith.cmpi"), report
    assert [f for f, action in outcomes if action == "proved"] == expected, report
    assert after.count("arith.cmpi") == len(outcomes) - len(expected)
    if log:
        save(name + ".txt", report)
        save(name + ".mlir", after)
    return after, report


def queries():
    code = read("availability")
    edited, result = opt(code, "--course-availability")
    assert "left@sum=0 argument@sum=1 sum@sum=1 strict=0" in result
    assert result.count("=111") == 2 and "=100 x.out(left)=0" in result
    save("availability.txt", result)
    save("edited.mlir", edited)
    for i, ir in enumerate((code, edited)):
        lib = compile_ir(f"choose{i}", ir)
        for c in (0, 1):
            v = 4 if c else 1
            check(lib, "choose", (c, 3), v + (v if i else 3))

    loads = read("loads")
    _, result = opt(loads, "--course-memory")
    assert "target=NoAlias middle=NoModRef" in result and "target=MayAlias" in result
    save("memory.txt", result)
    cse = opt(loads, "--cse", stock=True)[0]
    save("cse.mlir", cse)
    for fn in ("same", "other_index", "args", "fresh", "quiet", "nested", "call"):
        body = cse.split("@" + fn + "(")[1].split("func.func")[0]
        assert body.count("memref.load") == (1 if fn == "quiet" else 2)
    # Keep just the two-argument function, supply both buffers in the wrapper.
    args = loads[loads.index("func.func @args"):loads.index("func.func @fresh")]
    for share in (False, True):
        q = "%p" if share else "%q"
        wrapper = f"""
func.func @probe(%x: i32, %v: i32) -> i32 {{
  %i = arith.constant 0 : index
  %p = memref.alloca() : memref<2xi32>
  %q = memref.alloca() : memref<2xi32>
  memref.store %x, %p[%i] : memref<2xi32>
  %r = func.call @args(%p, {q}, %v) : (memref<2xi32>, memref<2xi32>, i32) -> i32
  return %r : i32
}}
"""
        lib = compile_ir(f"memory{int(share)}", args + wrapper)
        got = check(lib, "probe", (3, 9), 12 if share else 6, types=[I, I])
        trace.append(f"probe(3,9) share={share} -> {got[0]}")

    equality = opt(read("equality"), "--cse", stock=True)[0]
    a, d, r = equality.split("func.func @")[1:]
    assert a.count("arith.addi") == 1 and re.search(r"return (%\w+), \1 :", a)
    assert d.count("arith.divsi") == 2 and r.count("arith.addi") == 4
    save("equality.mlir", equality)

    reuse = read("reuse")
    shared = opt(reuse, "--cse", stock=True)[0]
    left, right = shared.split("func.func @dominating")
    assert left.count("arith.divsi") == 2 and right.count("arith.divsi") == 1
    assert shared.count("scf.if") == 1 and "memref.load" not in shared and "memref.store" in shared
    save("reuse.mlir", shared)
    for i, text in enumerate((reuse, shared)):
        lib = compile_ir(f"reuse{i}", text)
        for name in ("siblings", "dominating"):
            for c in (0, 1):
                for x, d, q in ((7, 2, 3), (-7, 2, -3), (7, -1, -7)):
                    check(lib, name, (c, x, d), q, types=[I, I, I])

    motion = read("motion")
    licm = opt(motion, "--loop-invariant-code-motion", stock=True)[0]
    dead = opt(motion, "--cse", stock=True)[0]
    assert licm.split("scf.for")[0].count("arith.divsi") == 1
    assert licm.split("scf.for")[1].split("func.func")[0].count("arith.divsi") == 1
    assert "arith.divsi" not in dead.split("@unused")[1] and "call @outside" in dead.split("@unused")[1]
    save("licm.mlir", licm)
    save("dead.mlir", dead)
    for i, ir in enumerate((motion, licm, dead)):
        lib = compile_ir(f"loop{i}", ir)
        check(lib, "unused", (6, 2), 6, [6], [I, I])
        for n, d in ((0, 0), (1, 2), (3, 2)):
            got = check(lib, "loop", (n, 6, d), n * 7, [4] * n, [X, I, I])
            trace.append(f"{('input','licm','cse')[i]} loop({n},6,{d}) -> {got}")


def stride():
    product = read("stride").replace("%step = arith.constant 8 : i32",
        "%four = arith.constant 4 : i32\n  %step = arith.muli %four, %four : i32")
    contrast = []
    for pre, expected in (([], "any"), (["--canonicalize"], "multiple")):
        ir, report = opt(product, *pre, "--course-multiple", "--course-solve")
        assert f"final lhs={expected} " in report
        assert ("arith.muli" in ir) == (not pre)
        contrast.append(("normalized" if pre else "original") + "\n" + ir + report)
    save("product.txt", "\n".join(contrast))
    rows = []
    for step in (16, 8):
        src = read("stride").replace("constant 8 :", f"constant {step} :")
        flags = ("--course-multiple", "--course-trace", "--course-solve")
        code, report = opt(src, *flags)
        goal = "multiple" if step == 16 else "any"
        assert f"final lhs={goal} " in report and f"last={goal} " in report
        save(f"step{step}.txt", report)
        lib = compile_ir(f"stride{step}", code)
        for flag in (0, 1):
            r = check(lib, "stride", (flag, 0), (32 + step * flag) % 16)
            trace.append(f"step={step} again={flag} residue={r[0]}")
        for n in (1, 4, 16, 64):
            # Keep every additional use live by reducing to a sum.
            body = ["  %low = arith.andi %t, %mask : i32"]
            last = "%low"
            for i in range(1, n):
                body.append(f"  %low{i} = arith.andi %t, %mask : i32")
                body.append(f"  %sum{i} = arith.addi {last}, %low{i} : i32")
                last = f"%sum{i}"
            many = src.replace(body[0], "\n".join(body)).replace("return %low :", f"return {last} :")
            _, log = opt(many, *flags)
            notify = log.count(" notify ")
            transfers = log.count(" use ")
            assert log.count(f"final lhs={goal} ") == n
            assert notify == n * (1 if step == 16 else 2)
            rows.append(f"step={step} observers={n} notifications={notify} andi_visits={transfers}")
    save("fanout.txt", "\n".join(rows))


def joins():
    source = read("join", True)
    direct = opt(source, "--my-use-bound")[0]
    assert direct.count("arith.cmpi") == 2
    after, _ = decide("scope", source, ["limited"], "--course-trace", log=True)
    expanded = opt(direct, "--my-expand")[0]
    assert expanded.rstrip() == (ROOT / "dialect/results/join.mlir").read_text().rstrip()
    no_rule, _ = decide("none", expanded, [], "--course-min=ignore")
    low, _ = decide("minimum", expanded, ["limited"])
    canon = opt(expanded, "--canonicalize", stock=True)[0]
    stock = opt(expanded, "--int-range-optimizations", stock=True)[0]
    assert stock == opt(expanded, "--int-range-optimizations", "--canonicalize", stock=True)[0]
    assert canon.count("arith.cmpi") == 2 and stock.count("arith.cmpi") == 1
    assert "arith.constant 1 : i32" in stock.split("@limited")[1]
    save("integer.mlir", stock)
    for i, code in enumerate((source, after, no_rule, low, stock)):
        lib = compile_ir(f"scope{i}", code)
        for x in values:
            for c in (0, 1):
                check(lib, "join", (c, x), int(c or x < 100))
                check(lib, "limited", (c, x), 1)

    fixed = source.replace("  %r =", "  %yes = arith.constant true\n  %r =", 1)
    fixed = fixed.replace('scope"(%x, %c)', 'scope"(%x, %yes)', 1)
    high, a = decide("fixed", fixed, ["limited"])
    low, b = decide("expanded", opt(fixed, "--my-expand")[0], ["join", "limited"])
    save("fixed.txt", "my.scope\n" + a + "scf.if\n" + b)
    for i, code in enumerate((high, low)):
        lib = compile_ir(f"fixed{i}", code)
        for c in (0, 1):
            check(lib, "join", (c, 120), 1)

    before = read("paths")
    after, path_report = decide("paths", before, ["blocks", "regions", "dead"], "--course-trace", log=True)
    assert "parallel final lhs=any " in path_report
    for i, code in enumerate((before, after)):
        lib = compile_ir(f"paths{i}", code)
        for x in values:
            check(lib, "dead", (x,), 1, types=[I])
            check(lib, "parallel", (x,), 1, types=[I])
            for c in (0, 1):
                for fn in ("blocks", "regions"):
                    check(lib, fn, (c, x), 1)

    before = read("loops")
    after, _ = decide("loops", before, ["seeded"], "--course-trace", log=True)
    for i, code in enumerate((before, after)):
        lib = compile_ir(f"loops{i}", code)
        for x in values:
            for n in (0, 1, 4):
                check(lib, "carry", (n, x), int(n > 0 or x < 100), types=[X, I])
                check(lib, "seeded", (n, x), 1, types=[X, I])
        for c in (0, 1):
            value = check(lib, "late", (c, 0), 1-c)
            trace.append(f"version={i} late({c},0) -> {value[0]}")

def calls():
    before = read("calls")
    after, _ = decide("calls", before, ["known_body", "event"], "--course-trace", log=True)
    local, a = decide("local", before, ["event"], "--course-intra")
    only, b = decide("single", before.split("func.func @large")[0],
                     ["known_body", "event", "small"])
    save("scope-of-call.txt", "intra\n" + a + "without @large\n" + b)
    for i, code in enumerate((before, after, local, only)):
        lib = compile_ir(f"calls{i}", code)
        check(lib, "small", (), 1, types=[])
        if i != 3:
            check(lib, "large", (), 0, types=[])
        for x in values:
            for c in (0, 1):
                check(lib, "known_body", (c, x), 1)
            check(lib, "indirect", (lib.outside, x), int(x < 100), [x], [ct.c_void_p, I])
            for name in ("event", "external"):
                got = check(lib, name, (x,), int(name == "event" or x < 100), [x], [I])
                if x == 100:
                    trace.append(f"version={i} {name}(100) -> {got}")


def consumer():
    before = read("consumers")
    after, _ = decide("consumers", before, ["edit", "branch"])
    _, both = opt(before, "--course-solve", "--course-edit", "--course-solve")
    edited, _ = decide("edit", before, ["branch"], "--course-edit")
    save("edit.txt", both)
    assert "edit final lhs=below" in both and "edit final lhs=any" in both
    clean = opt(after, "--canonicalize")[0]
    assert "cf.cond_br" in after and "cf.cond_br" not in clean
    assert "my.clamp" in clean.split("@branch")[1]
    save("replaced.mlir", after)
    save("clean.mlir", clean)
    lib = compile_ir("clean", clean)
    for x in values:
        check(lib, "branch", (x,), min(99, max(-4, x)), types=[I])
    wrong_order = opt(after, "--course-edit")[0]
    for i, ir in enumerate((before, after, edited, wrong_order)):
        lib = compile_ir(f"edit{i}", ir)
        for x in values:
            # Editing an already specialized program does not undo the fold.
            value = check(lib, "edit", (x,), int(i != 2 or x < 100), types=[I])
            check(lib, "branch", (x,), min(99, max(-4, x)), types=[I])
            check(lib, "swapped", (x,), 1, types=[I])
            check(lib, "unsigned", (x,), int(x >= 0), types=[I])
            if x == 100:
                trace.append(f"{('original','specialized','edit-first','edit-after')[i]} edit(100) -> {value[0]}")

    records, out = [], []
    for model, expected in (("off", []), ("exact", ["known"])):
        changed, row = decide(model, read("bounds", True), expected, "--my-model=" + model)
        expanded = opt(changed, "--my-expand", "--my-model=" + model)[0]
        prior = ROOT / "dialect/results" / f"expanded-{model}.mlir"
        assert expanded.rstrip() == prior.read_text().rstrip()
        out.append(opt(expanded, "--int-range-optimizations", "--canonicalize", stock=True)[0])
        records.append(model + "\n" + row)
    save("model.txt", "".join(records))
    assert out[0] == out[1]
    save("converged.mlir", out[0])


def feedback():
    src = read("feedback")
    once, log1 = decide("first", src, ["split", "parallel"])
    assert re.findall(r"(proved|keep)$", log1, re.M) == ["proved", "keep"] * 2
    twice, log2 = decide("second", once, ["split"])
    clean = opt(once, "--canonicalize")[0]
    assert "arith.cmpi" not in clean and clean.count("arith.constant 1 : i32") == 2
    save("feedback.txt", "first\n" + log1 + "second\n" + log2)
    save("feedback.mlir", twice)
    save("feedback-clean.mlir", clean)
    for i, ir in enumerate((src, once, twice, clean)):
        lib = compile_ir(f"feedback{i}", ir)
        for x in values:
            for name in ("split", "parallel"):
                check(lib, name, (x,), 1, types=[I])


def minimum():
    source = read("minimum")
    reports = []
    for rule, expected in (("ignore", []), ("right", ["right99"]),
                           ("either", ["right99", "left99", "before_join"]),
                           ("facts", ["right99", "left99", "through_join", "before_join"])):
        code, report = decide(rule, source, expected, "--course-min=" + rule)
        reports.append(rule + "\n" + report)
        # Internal i1 results and differing signatures. Expose (i32,i32) -> i32.
        wrappers = []
        for name, args, types in (("right99", "%x", "i32"), ("left99", "%x", "i32"),
                ("left100", "%x", "i32"), ("through_join", "%x, %c", "i32, i1"),
                ("correlated", "%c", "i1"), ("before_join", "%c", "i1")):
            wrappers.append(f"""
  func.func @test_{name}(%flag: i32, %x: i32) -> i32 {{
    %zero = arith.constant 0 : i32
    %c = arith.cmpi ne, %flag, %zero : i32
    %ok = func.call @{name}({args}) : ({types}) -> i1
    %r = arith.extui %ok : i1 to i32
    return %r : i32
  }}""")
        lib = compile_ir("min" + rule, code.rstrip()[:-1] + "".join(wrappers) + "\n}\n")
        for name in ("right99", "left99", "left100", "through_join", "correlated", "before_join"):
            for x in values:
                for c in (0, 1):
                    check(lib, "test_" + name, (c, x), int(name != "left100" or x < 100), types=[I, I])
    save("rules.txt", "".join(reports))


def main():
    global BIN
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--compare", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        parser.error("enable Python assertions")
    if not args.build:
        if args.compare:
            parser.error("--compare needs --build")
        for step in (16, 8):
            lines = (REF / f"step{step}.txt").read_text()
            assert ("final lhs=multiple " if step == 16 else "final lhs=any ") in lines
            print(f"step {step}\n{lines}")
        print("Reading stored traces only. Use --build to run MLIR and CPU tests.")
        return
    if "LLVM" not in os.environ:
        parser.error("set LLVM to the LLVM/MLIR 20.1.8 build root")
    llvm = Path(os.environ["LLVM"]).resolve()
    BIN = llvm / "bin"
    OUT.mkdir(parents=True, exist_ok=True)
    subprocess.run(["cmake", "-S", ROOT, "-B", BUILD, "-G", "Ninja",
                    "-DCMAKE_BUILD_TYPE=Release", "-DCOURSE_WITH_FLOW=ON",
                    "-DMLIR_DIR=" + str(llvm / "lib/cmake/mlir")], check=True)
    subprocess.run(["cmake", "--build", BUILD, "--target", "course-opt", "-j2"], check=True)
    queries()
    stride()
    joins()
    calls()
    consumer()
    feedback()
    minimum()
    save("execution.txt", "\n".join(trace))
    if args.compare:
        for ref in sorted(REF.glob("*.*")):
            assert ref.read_text() == (OUT / ref.name).read_text(), ref.name
    print(count, "CPU calls checked. See runs/analysis/observed/.")


if __name__ == "__main__":
    main()
