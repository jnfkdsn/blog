"""MLIR 20.1.8: trace the same definition from its syntax to its consumers."""
import argparse
import ctypes as ct
import os
import re
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BUILD = ROOT / "runs" / "dialect"
GEN = BUILD / "dialect"
OUT = BUILD / "observed"
OPT = BUILD / "course-opt"
REF = HERE / "results"


def run(*args, text="", ok=True):
    p = subprocess.run(args, cwd=HERE, input=text, text=True, capture_output=True, timeout=90)
    if (p.returncode == 0) != ok or p.returncode < 0:
        raise RuntimeError((args, p.returncode, p.stderr[:1000]))
    return p


def read(key):
    return (HERE / "inputs" / (key + ".mlir")).read_text()


def save(key, data):
    (OUT / key).write_text(data.strip() + "\n")


def opt(ir, *args, ok=True):
    return run(OPT, "--mlir-disable-threading", "--verify-each", *args, text=ir, ok=ok)


def syntax(bin_dir):
    generic = "--mlir-print-op-generic"
    for name in ("contracts", "groups", "scope", "shapes", "refine", "patterns"):
        text = opt(read(name)).stdout
        full = opt(text, generic).stdout
        assert opt(read(name), generic).stdout == full
        if name == "groups":
            assert 'course.tag = "v"' in full and 'course.note = "keep"' in full
            assert 'array<i32: 1, 1, 1>, scale = 1 : i32' in full
            assert 'array<i32: 0, 0, 0>, scale = 2 : i32' in full
        assert opt(full).stdout == text and opt(opt(full).stdout, generic).stdout == full
        if name in ("groups", "contracts"):
            save(name + "-generic.mlir", full)
    probe = run(GEN / "my-probe")
    save("builder.txt", probe.stdout + probe.stderr)
    # An unknown op can be transported in generic form but has no clamp verifier.
    raw = 'func.func @bad(%x: i32) { "my.clamp"(%x) <{lower = 9 : i32, upper = 7 : i32}> : (i32) -> i32\n return }'
    run(bin_dir / "mlir-opt", "--allow-unregistered-dialect", text=raw)
    groups = opt(read("groups"), generic).stdout
    bad = [
        ("generic", raw, "lower <= upper"),
        ("syntax", read("contracts").replace("bounds(-4", "bounds[-4", 1), "expected"),
        ("width", raw.replace("9 : i32", "9 : i64"), "lower"),
        ("range", read("contracts").replace("!my.range<-4", "!my.range<-3"), "match bounds"),
        ("ordered", read("contracts").replace("#my.bounds<-4", "#my.bounds<9"), "ordered"),
        ("segments", groups.replace("1, 1, 1", "1, 0, 1"), "size"),
        ("optional", groups.replace("1, 1, 1", "1, 0, 2"), "0 or 1"),
        ("pair", groups.replace("1, 1, 1", "1, 2, 0"), "equal input"),
        ("groups", groups.replace("1, 0, 2", "1, 0, 1"), "size"),
        ("results", groups.replace("1, 0, 2", "1, 2"), "one result"),
        ("capture", read("scope").replace("my.add %v", "my.add %x", 1), "outside"),
        ("entry", read("scope").replace("^bb0(%v: i32):", "^bb0(%v: i32, %u: i32):", 1), "successor"),
        ("yield", read("scope").replace("my.yield", "func.return", 1), "return"),
        ("rank", read("shapes").replace("?x4xf32", "4xf32"), "rank-two"),
        ("return", read("refine").replace("return %r : tensor<?x4", "return %y : tensor<8x4"), "return"),
    ]
    lines = []
    for label, text, key in bad:
        msg = opt(text, ok=False).stderr.split("error: ", 1)[-1].splitlines()[0]
        assert key in msg, (label, msg)
        lines.append(f"{label}: {msg}")
    end = read("scope").replace("my.yield %sum : i32", '"other.end"(%v) : (i32) -> ()', 1)
    err = opt(end, "--allow-unregistered-dialect", ok=False).stderr
    assert "'my.scope' op requires my.yield" in err
    lines.append("parent: " + err.split("error: ", 1)[1].splitlines()[0])
    save("rejected.txt", "\n".join(lines))

    # The generated parsers accept these noncanonical forms in MLIR 20.1.8.
    fields = read("fields")
    after = opt(fields).stdout
    assert "bounds(-4, 99)" in after.split("@generic")[0]
    assert "bounds(-4, 100)" in after.split("@generic")[1]
    assert "weights(%arg1) seed %arg2" in after and after.count("seed") == 1
    assert "arith.cmpi" not in opt(fields, "--my-use-bound").stdout
    assert "equal input" in opt(fields.replace("{operandSegmentSizes = array<i32: 1, 1, 1>}", ""),
                                ok=False).stderr
    save("fields.mlir", after)


def signed(n):
    return (n + 2**31) % 2**32 - 2**31


def execute(bin_dir):
    sys.path.insert(0, str(ROOT.parent / "ir-construction"))
    import run as cpu
    cpu.OUT = cpu.RUN = OUT
    args = [ct.c_int32]
    rows = []

    def lower(name, ir):
        result = opt(ir, "--my-expand").stdout
        assert "my." not in result
        save(name + ".mlir", result)
        return cpu.compile_cpu(bin_dir, name, result, keep_cf=False)

    scalar = lower("apply", read("contracts").split("func.func @unused")[0])
    for x in (-2**31, -5, -4, -1, 0, 7, 8, 2**31-1):
        val, calls = cpu.observe(scalar, "apply", x, types=args)
        assert (val, calls) == (min(max(x, -4), 7), [])
        rows.append(f"apply {x} -> {val}")

    for name, sizes in (("left", "1, 0, 2"), ("middle", "0, 1, 2")):
        lib = lower(name, read("partition").replace("1, 0, 2", sizes))
        val, calls = cpu.observe(lib, "first", 6, 3, 2, types=args * 3)
        assert (val, calls) == (6 if name == "left" else 0, [])
        rows.append(f"first [{sizes}] (6,3,2) -> {val}")

    code = read("scope")
    save("edges.txt", opt(code, "--my-report").stderr)
    lib = lower("scope", code)
    for x in (5, -2, 2**31-1):
        val, calls = cpu.observe(lib, "once", x, types=args)
        assert (val, calls) == (signed(x + 2), [])
        rows.append(f"once {x} -> {val} {calls}")
        for guard in (0, 1):
            val, calls = cpu.observe(lib, "guarded", guard, x)
            assert (val, calls) == ((signed(x + 2), [x]) if guard else (x, []))
            rows.append(f"guarded {guard} {x} -> {val} {calls}")
    # The return no longer distinguishes the two paths, but the call still does.
    lib = lower("same", code.replace("constant 2 :", "constant 0 :"))
    for guard in (0, 1):
        val, calls = cpu.observe(lib, "guarded", guard, 5)
        assert (val, calls) == (5, [5] if guard else [])
        rows.append(f"same {guard} 5 -> {val} {calls}")
    save("execution.txt", "\n".join(rows))

    old = (ROOT / "reference/interfaces.mlir").read_text()
    for mode in ("off", "exact"):
        after = opt(old, "--my-model=" + mode, "--my-report", "--canonicalize")
        assert ("bounds=unknown" in after.stderr) == (mode == "off")
        assert "my.clamp " not in after.stdout and "my.opaque_clamp" in after.stdout
    rows = []
    for mode, count in (("off", 2), ("exact", 1), ("wrong", 0)):
        flag = "--my-model=" + mode
        report = opt(read("contracts"), flag, "--my-report").stderr
        assert "bounds=unknown" in report if mode == "off" else "bounds=unknown" not in report
        save(mode + ".txt", report)
        ir = opt(read("bounds"), flag, "--my-use-bound").stdout
        assert ir.count("arith.cmpi") == count
        save(mode + ".mlir", ir)
        lib = lower("expanded-" + mode, ir)
        for name in ("known", "border"):
            for x in (98, 99, 100, 101):
                val, calls = cpu.observe(lib, name, x, types=args)
                expected = int(min(max(x, -4), 99 if name == "known" else 100) < 100)
                mismatch = mode == "wrong" and name == "border" and x >= 100
                assert not calls and (val != expected) == mismatch
                rows.append(f"{mode} {name} {x} -> {val} expected {expected}")
    save("comparisons.txt", "\n".join(rows))

    join = opt(read("join"), "--my-use-bound").stdout
    assert join.count("arith.cmpi") == 2
    lib = lower("join", join)
    rows = []
    for name in ("join", "limited"):
        for guard in (0, 1):
            value, log = cpu.observe(lib, name, guard, 120)
            assert (value, log) == (int(guard or name == "limited"), [])
            rows.append(f"{name} {guard} 120 -> {value}")
    save("join.txt", "\n".join(rows))


def type_pairs():
    # Keep the result unused. The function signature cannot reject a result here.
    rows = []
    for src, dst, reason in (("?", "?", ""), ("8", "8", ""),
                             ("?", "8", "inferred type"), ("8", "?", "inferred type"),
                             ("7", "8", "requires the same type"),
                             ("0", "1", "requires the same type")):
        x, y = (f"tensor<{n}x4xf32>" for n in (src, dst))
        ir = (f'func.func @check(%x: {x}) {{\n'
              f'  %y = "my.add_one"(%x) : ({x}) -> {y}\n  return\n}}\n')
        result = opt(ir, ok=not reason)
        msg = "accepted"
        if reason:
            msg = result.stderr.split("error: ", 1)[-1].splitlines()[0]
            assert reason in msg, (ir, msg)
        rows.append(f"{src} -> {dst}: {msg}")
    save("type-pairs.txt", "\n".join(rows))


def check_chain(ir, adds, queries, depth):
    # This straight-line example has one input and a single chain of add_one.
    assert ir.count("my.add_one") == adds and ir.count("tensor.dim") == queries
    arg = re.search(r"@rows\((%\w+):", ir)[1]
    origins = dict(re.findall(r"(%\w+) = my.add_one (%\w+)", ir))
    dims = {v: (src, axis) for v, src, axis in re.findall(
        r"(%\w+) = tensor.dim (%\w+), (%\w+) :", ir)}
    src, axis = dims[re.search(r"return (%\w+) : index", ir)[1]]
    zeros = set(re.findall(r"(%\w+) = arith.constant 0 : index", ir))
    assert axis in zeros, ("expected row dimension", ir)
    for _ in range(depth):
        src = origins[src]
    assert src == arg, ir


def dimensions(bin_dir):
    type_pairs()
    shapes = opt(read("shapes"), "--my-shapes")
    assert shapes.stderr.count("tensor.dim") == 4
    assert "dims 0 4" in shapes.stderr
    save("dimensions.txt", shapes.stderr)
    save("dimensions.mlir", shapes.stdout)
    clean = opt(shapes.stdout, "--canonicalize").stdout
    assert "my.add_one" not in clean.split("@rows")[1]
    save("forwarded.mlir", clean)
    raw = chain = opt(read("chain")).stdout
    check_chain(raw, 2, 1, 2)
    for visit in (1, 2):
        raw = opt(raw, "--my-shapes").stdout
        check_chain(raw, 2, 1 + visit, 2 - visit)
        save(f"chain-raw-{visit}.mlir", raw)
        chain = opt(chain, "--my-shapes", "--canonicalize").stdout
        check_chain(chain, 2 - visit, 1, 2 - visit)
        save(f"chain-{visit}.mlir", chain)
    checked = run(bin_dir / "mlir-opt", "--convert-shape-constraints",
                  text=read("broadcast")).stdout
    assert "shape.is_broadcastable" in checked and "cf.assert" in checked
    save("checked.mlir", checked)
    # Compile the predicate itself; do not execute a failing assertion.
    import run as cpu
    pair = run(bin_dir / "mlir-opt", "--convert-shape-to-std", "--canonicalize",
               text=read("pair")).stdout
    save("pair.mlir", pair)
    lib = cpu.compile_cpu(bin_dir, "pair", pair, keep_cf=False)
    rows = []
    for x in (0, 1, 2, 3):
        for y in (0, 1, 2, 3):
            bit, events = cpu.observe(lib, "pair", x, y, types=[ct.c_int32] * 2)
            assert not events and bit == int(x == y or x == 1 or y == 1)
            rows.append(f"{x} {y} -> {bit}")
    save("pairs.txt", "\n".join(rows))


def check_pattern(bin_dir, key, ir):
    assert ir.count("my.add") == {"patterns": 3, "revisit": 1}[key]
    run(bin_dir / "FileCheck", HERE / "inputs" / (key + ".mlir"), text=ir)


def observe_tuple(bin_dir, mode, name, ir):
    # One scalar entry per projection. Only valid for these pure, total functions.
    import run as cpu
    k = {"shared": 5, "revisit": 3}[name]
    types = ", ".join(["i32"] * k)
    wrappers = []
    for i in range(k):
        wrappers.append(f"""
  func.func @{name}_at{i}(%x: i32, %n: i32) -> i32 {{
    %rs:{k} = func.call @{name}(%x, %n) : (i32, i32) -> ({types})
    return %rs#{i} : i32
  }}""")
    assert ir.rstrip().endswith("}")
    code = ir.rstrip()[:-1] + "".join(wrappers) + "\n}\n"
    expanded = opt(code, "--my-expand").stdout
    assert "my." not in expanded
    lib = cpu.compile_cpu(bin_dir, mode + "-" + name, expanded, keep_cf=False)
    for x, n in ((3, 5), (-4, 2), (0, 0), (2**31 - 1, 1)):
        expected = ((x, signed(x + 1), x, x, signed(x + n))
                    if name == "shared" else (0, x, n))
        actual = []
        for i in range(k):
            value, events = cpu.observe(lib, f"{name}_at{i}", x, n, types=[ct.c_int32] * 2)
            assert not events
            actual.append(value)
        assert tuple(actual) == expected, (mode, name, x, n, actual, expected)
        yield f"{mode} {name}({x}, {n}) -> {tuple(actual)}"


def patterns(bin_dir):
    inc = ["-I", "."]
    for p in (GEN / "include-paths.txt").read_text().strip().split(";"):
        inc.extend(["-I", p])
    pdll = bin_dir / "mlir-pdll"
    tool = bin_dir / "mlir-opt"
    pdl = run(pdll, *inc, "-x=mlir", "patterns.pdll").stdout
    pdl = run(tool, text=pdl).stdout
    save("rule.mlir", pdl)
    interp = run(tool, "--convert-pdl-to-pdl-interp", text=pdl).stdout
    assert 'apply_constraint "IsZero"' in interp and "record_match" in interp
    save("interpreter.mlir", interp)
    invalid = (HERE / "patterns.pdll").read_text().replace("IsZero(z)", "IsZero(missing)")
    error = run(pdll, *inc, "-x=mlir", "-", text=invalid, ok=False).stderr
    assert "missing" in error
    invalid_drr = (HERE / "Patterns.td").read_text().replace("IsZero $zero", "IsZero $missing")
    drr_error = run(bin_dir / "mlir-tblgen", *inc, "-gen-rewriters", "-",
                    text=invalid_drr, ok=False).stderr
    assert "missing" in drr_error
    save("pattern-error.txt", drr_error.splitlines()[0] + "\n" + error.splitlines()[0])
    results, revisited, values = [], [], []
    for name in ("cpp", "drr", "pdl"):
        result = opt(read("patterns"), "--my-patterns=kind=" + name,
                     "--my-pdl-file=" + str(OUT / "rule.mlir")).stdout
        check_pattern(bin_dir, "patterns", result)
        values.extend(observe_tuple(bin_dir, name, "shared", result))
        results.append(result)
        revisit = opt(read("revisit"), "--my-patterns=kind=" + name,
                      "--my-pdl-file=" + str(OUT / "rule.mlir")).stdout
        check_pattern(bin_dir, "revisit", revisit)
        values.extend(observe_tuple(bin_dir, name, "revisit", revisit))
        revisited.append(revisit)
    save("pattern-values.txt", "\n".join(values))
    assert len(set(revisited)) == 1
    save("revisit.mlir", revisited[0])
    assert len(set(results)) == 1
    save("matched.mlir", results[0])

    # Both constraints are well formed. Only one tests the operand being discarded.
    import run as cpu
    swapped = (HERE / "patterns.pdll").read_text().replace("IsZero(z)", "IsZero(x)")
    bad_pdl = run(pdll, *inc, "-x=mlir", "-", text=swapped).stdout
    (OUT / "swapped.tmp").write_text(bad_pdl)
    trace = []
    for file, name, expected in (("rule.mlir", "right", 7), ("swapped.tmp", "wrong-side", 0)):
        after = opt(read("side"), "--my-patterns=kind=pdl",
                    "--my-pdl-file=" + str(OUT / file)).stdout
        save(name + ".mlir", after)
        lib = cpu.compile_cpu(bin_dir, name, opt(after, "--my-expand").stdout, keep_cf=False)
        value, log = cpu.observe(lib, "side", 7, types=[ct.c_int32])
        assert (value, log) == (expected, [])
        trace.append(f"{name} side(7) -> {value}; original 7")
    save("side.txt", "\n".join(trace))


def replay(folder):
    # An independent arithmetic check of the records, without MLIR.
    lines = (folder / "comparisons.txt").read_text().splitlines()
    expected = []
    for mode in ("off", "exact", "wrong"):
        for name, hi in (("known", 99), ("border", 100)):
            for x in (98, 99, 100, 101):
                ref = int(min(x, hi) < 100)
                expected.append(f"{mode} {name} {x} -> {1 if mode == 'wrong' else ref} expected {ref}")
    assert lines == expected
    for i in (2, 10, 18):
        print(lines[i], "|", lines[i+4])
    print("24 recorded comparisons checked. Intentional mismatches: wrong / border at 100 and 101.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", action="store_true", help="build the compiler and run the experiments")
    parser.add_argument("--compare", action="store_true", help="compare regenerated records too")
    opts = parser.parse_args()
    if not __debug__:
        parser.error("enable Python assertions")
    if not opts.build:
        if opts.compare:
            parser.error("--compare needs --build")
        return replay(REF)
    if not os.environ.get("LLVM"):
        parser.error("set LLVM to the LLVM 20.1.8 installation or build directory")
    llvm = Path(os.environ["LLVM"]).resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    subprocess.run(["cmake", "-S", ROOT, "-B", BUILD, "-G", "Ninja",
                    "-DCMAKE_BUILD_TYPE=Release", "-DCOURSE_WITH_MY=ON",
                    "-DMLIR_DIR=" + str(llvm / "lib/cmake/mlir")], check=True)
    subprocess.run(["cmake", "--build", BUILD, "--target", "course-opt", "my-probe", "-j2"], check=True)
    syntax(llvm / "bin")
    execute(llvm / "bin")
    dimensions(llvm / "bin")
    patterns(llvm / "bin")
    replay(OUT)
    if opts.compare:
        for ref in sorted(REF.glob("*.*")):
            assert ref.read_text() == (OUT / ref.name).read_text(), ref.name
    print("Dialect experiments passed. See runs/dialect/observed/.")


if __name__ == "__main__":
    main()
