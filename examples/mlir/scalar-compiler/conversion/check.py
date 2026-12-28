"""Review the stored observations, or rebuild the complete scalar path."""
import argparse
import ctypes as ct
from pathlib import Path
import re
import subprocess
from compiler import (ROOT, BUILD, HERE, OUT, tools, cpu, opt, integer_ir,
                      compile_source, observe, deliver, source)

REF = HERE / "results"
X = (-2**31, -5, -4, -1, 0, 1, 2, 7, 8, 20, 22, 98, 99, 100, 101, 120, 2**31-1)
I = ct.c_int32
count = 0


def save(name, text):
    (OUT / 'records' / name).write_text(text.strip() + "\n")


def read(name):
    return (HERE / "inputs" / (name + ".mlir")).read_text()


def convert(text, *flags, expect=None):
    return opt(text, "--course-convert", *flags, expect=expect)


def invoke(lib, fn, args, expected, events=(), types=None):
    global count
    got = cpu.observe(lib, fn, *args, types=types)
    assert got == (expected, list(events)), (fn, args, got, expected, events)
    count += 1
    return got


def native(name, ir):
    return cpu.compile_cpu(tools(), name, integer_ir(ir), keep_cf=False)


def error(log):
    return next(line.split("error: ")[1] for line in log.splitlines() if "error: " in line)


def targets():
    text = read("target")
    original = opt(text)[0]
    reports = []
    for name in ("full", "partial", "analysis", "recursive"):
        code, msg = convert(text, "--course-steps", "--course-mode=" + name,
                            expect="failed to legalize" if name == "full" else None)
        if name == "full":
            assert "my.opaque_clamp" in error(msg) and "insert " not in msg
            msg = msg.split("<stdin>")[0] + error(msg)
        elif name == "partial":
            assert "kept my.opaque_clamp" in msg and "arith.minsi" in code
            save("partial.mlir", code)
        elif name == "analysis":
            assert code == original and "analysis my.opaque_clamp no" in msg
            assert "analysis my.clamp yes" in msg
        else:
            assert code == original and not msg
        reports.append(name + "\n" + (msg.strip() or "(no attempts)"))
    _, msg = convert(text, "--course-mode=partial", "--course-disable=clamp",
                     expect="explicitly marked illegal")
    reports.append("partial without clamp\n" + error(msg))
    save("target.txt", "\n\n".join(reports))


def paths():
    src = read("read")
    reports, forms = [], {}
    for name in ("direct", "staged", "try", "blocked"):
        ir, msg = convert(src, "--course-path=" + name, "--course-steps",
                          "--mlir-print-ir-after-failure",
                          expect="failed to legalize" if name == "blocked" else None)
        if name == "blocked":
            assert "insert " not in msg and "my.limit" in msg.split("IR Dump After")[-1]
            reports.append("blocked\n" + msg.split("<stdin>")[0] + error(msg))
            save("rolled-back.mlir", msg[msg.index("module {"):])
            continue
        assert "adaptor=i32" in msg and "insert my.opaque" not in msg
        reports.append(name + "\n" + msg)
        forms[name] = ir
        lib = native(name, ir)
        for x in X:
            invoke(lib, "clip", (x,), min(7, max(-4, x)), types=[I])
    assert forms["try"] == forms["staged"] == forms["direct"]
    save("read.mlir", forms["direct"])
    for n in (1, 8, 32):
        many = "\n".join(src.replace("@clip", f"@clip{i}") for i in range(n))
        for name in ("direct", "try"):
            _, msg = convert(many, "--course-path=" + name, "--course-steps")
            attempts = msg.count("try limit")
            assert attempts == n * (1 if name == "direct" else 2)
            reports.append(f"limits={n} path={name} limit_attempts={attempts}")
    save("paths.txt", "\n".join(reports))


def boundaries():
    _, signature = opt(read("signatures"), "--course-signatures")
    assert "tuple<> -> dropped" in signature and "other rejected" in signature
    save("signature.txt", signature)
    attrs, _ = convert(read("attributes"))
    assert 'i32 {my.note = "unit"}, i32 {my.note = "pair"}' in attrs
    save("misplaced-attrs.mlir", attrs)
    ir, _ = convert(read("empty"))
    assert "tuple" not in ir
    save("empty.mlir", ir)
    invoke(native("empty", ir), "erase_unit", (19, 2), 17, types=[I, I])
    for bits, flag in ((64, ""), (32, "=index-bitwidth=32")):
        ir = cpu.run(tools() / "mlir-opt", "--convert-func-to-llvm" + flag, ir=read("index"))
        assert f"i{bits}) -> i{bits}" in ir
        save(f"index{bits}.mlir", ir)
    src = read("range")
    reports = []
    for key, op in (("call", "func.call"), ("return", "func.return"),
                    ("branch", "cf.br"), ("region", "scf.if")):
        _, msg = convert(src, "--course-disable=" + key, expect="failed to legalize")
        assert op in error(msg)
        reports.append(key + "  " + error(msg))
    save("omissions.txt", "\n".join(reports))
    out, _ = convert(src)
    save("range.mlir", out)
    lib = native("range", out)
    for fn in ("pick", "choose"):
        for c in (0, 1):
            for x in X:
                invoke(lib, fn, (c, x), min(7, max(-4, x)) if c else 2)


def bridges():
    src = read("mixed")
    logs = []
    for keep in ("user", "def"):
        flag = "--course-hold=" + keep
        code, log = convert(src, flag, "--course-steps")
        assert ("source " if keep == "user" else "target ") in log
        save("keep-" + keep + ".mlir", code)
        logs.append(keep + "\n" + log)
        final, _ = convert(code)
        lib = native(keep, final)
        for x in X:
            invoke(lib, "both", (x,), min(7, max(-4, x)) * 2, types=[I])
        pending, _ = convert(src, flag, "--course-bridge=defer")
        assert "unrealized_conversion_cast" in pending
        save("cast-" + keep + ".mlir", pending)
        for mode in ("analysis", "full"):
            _, bad = convert(src, flag, "--course-bridge=missing",
                             "--course-mode=" + mode, expect="unresolved materialization")
            note = next(line.split("note: ")[1] for line in bad.splitlines()
                        if "note: see existing live user here:" in line)
            assert ("my.as_int" if keep == "user" else "arith.addi") in note, note
            logs.append(mode + "  " + error(bad) + "\n  " + note)
    save("bridges.txt", "\n".join(logs))
    out = cpu.run(tools() / "mlir-opt", "--allow-unregistered-dialect",
                  "--reconcile-unrealized-casts", ir=read("roundtrip"))
    assert "cast" not in out
    save("roundtrip.mlir", out)


    text = read("roundtrip")
    _, full = convert(text, expect="failed to legalize")
    part, kept = convert(text, "--course-mode=partial")
    assert part.count("unrealized_conversion_cast") == 1 and "return %arg0" in part
    _, report = convert(text, "--course-mode=analysis")
    assert re.findall(r"analysis builtin.unrealized_conversion_cast (\w+)", report) == ["no", "yes"]
    save("fold.txt", error(full) + "\n" + kept + part + report)


def selection():
    original = read("select")
    direct, _ = convert(original, "--course-open-select")
    assert "my." not in direct and "scf.if" in direct
    ir, _ = opt(original, "--canonicalize")
    assert "arith.select" in ir
    save("select-high.mlir", ir)
    _, log = convert(ir, "--course-disable=select", expect="failed to legalize")
    assert "arith.select" in error(log)
    # The scalar range pattern must decline a select on a split pair.
    other = """func.func @other(%c: i1, %p: tuple<i32,i32>, %q: tuple<i32,i32>)
        -> tuple<i32,i32> {
      %v = arith.select %c, %p, %q : tuple<i32,i32>
      return %v : tuple<i32,i32>
    }"""
    _, failed = convert(other, expect="failed to legalize")
    assert "arith.select" in error(failed)
    fixed, _ = convert(ir)
    assert "my." not in fixed and "arith.select" in fixed
    save("select-closed.mlir", fixed)
    lib = native("select", fixed)
    for flag in (0, 1):
        for x in X:
            invoke(lib, "pick", (flag, x), min(7, max(-4, x)) if flag else 2)
    rows = ["round maxsi limit as_int"]
    for i in range(1, 4):
        ir, _ = convert(ir, "--course-open-select")
        if i == 1:
            save("select-open.mlir", ir)
        counts = [ir.count(s) for s in ("arith.maxsi", "my.limit", "my.as_int")]
        assert counts == [2*i, 2, 1]
        rows.append(f"{i} " + " ".join(map(str, counts)))
    save("select.txt", "\n".join(rows) + "\nwithout RangeSelect: " + error(log))


def pairs():
    logs = []
    for name, flags in (("normal", ()), ("swap", ("--course-swap-pair",))):
        out, _ = convert(read("pair"), *flags)
        save(name + ".mlir", out)
        lib = native(name, out)
        for c in (0, 1):
            for x in X + (-2147483626,):
                a, b = (x, 22) if c else (7, 3)
                diff = a-b if name == "normal" else b-a
                got = invoke(lib, "probe", (c, x), I(diff).value, [I(a+b).value, 5])
                if x in (20, 22, -2147483626):
                    logs.append(f"{name} probe({c},{x}) -> {got}")
    save("pairs.txt", "\n".join(logs))


def scope():
    src = (ROOT / "dialect/inputs/join.mlir").read_text()
    for name, flags in (("base", ()), ("fast", ("--course-solve", "--course-replace"))):
        ir, _ = opt(src, *flags, "--course-convert")
        save("scope-" + name + ".mlir", ir)
        assert ir.count("arith.cmpi") == (2 if not flags else 1)
        lib = native("scope-" + name, ir)
        for c in (0, 1):
            for x in X:
                invoke(lib, "join", (c, x), int(c or x < 100))
                invoke(lib, "limited", (c, x), 1)


def handoffs():
    global count
    src = (HERE / "inputs/same-name.toy").read_text()
    sample = compile_source(src, "symbol")
    result = observe(sample, 1, 17)
    count += 2
    assert result == (17, [])
    log = [f"@unrealized_conversion_cast(1,17) tree = base = fast {result}"]
    # A note that looks like unconverted syntax is just metadata.
    integer_ir('module attributes {my.note = "my.limit tuple<i32>"} {}')
    # These inputs verify as MLIR. Different representations still fail the
    # scalar handoff. In particular, a declaration has no block to inspect.
    for name, text, llvm, why in (
        ("limit", read("read"), False, "unexpected operation"),
        ("cast", read("roundtrip"), False, "unexpected operation"),
        ("parameter", "func.func private @f(!my.range<-4, 7>)", False, "parameter type"),
        ("result", "func.func private @f() -> tuple<i32, i32>", False, "return type"),
        ("block", "func.func @f() { return ^dead(%v: index): return }",
         False, "block argument type"),
        ("constant", "func.func @f() { %v = arith.constant 2 : i64 return }",
         False, "result type"),
        ("llvm-cast", read("roundtrip").replace("func.func", "llvm.func")
         .replace("return %b", "llvm.return %b"), True, "unexpected operation"),
        ("llvm-width", "llvm.func @f(i64) -> i64", True, "parameter type"),
    ):
        flag = "--course-check-output" + ("=llvm" if llvm else "")
        _, diag = opt(text, flag, expect=why)
        if "cast" in name:
            assert "builtin.unrealized_conversion_cast" in error(diag)
        log.append(f"{name}  {error(diag)}")
    save("handoffs.txt", "\n".join(log))


def library_values(lib):
    rows = ["function x expected observed below100"]
    for high in (99, 100):
        wrong_value = wrong_bit = 0
        for x in X:
            expected = min(high, max(-4, x))
            y, _ = invoke(lib, f"clip{high}", (x,), expected, types=[I])
            rows.append(f"clip{high} {x} {expected} {y} {int(y < 100)}")
            # Alternative functions for the observation experiment only.
            candidate = 0 if high == 99 else x
            wrong_value += candidate != expected
            wrong_bit += (candidate < 100) != (expected < 100)
        assert (wrong_value, wrong_bit) == (16 if high == 99 else 5, 0)
        rows.append(f"alternative clip{high}: wrong_value={wrong_value} wrong_bit={wrong_bit}")
    save("library-values.txt", "\n".join(rows))


def library():
    # Present the same two computations inline or via an opaque C boundary.
    original = (ROOT / "dialect/inputs/bounds.mlir").read_text()
    expanded, _ = opt(original, "--my-expand")
    calls = read("library")
    report = []
    external = {}
    for name, text, flags in (("inline", expanded, ()), ("opaque", calls, ()),
                              ("contract", calls, ("--course-library99",))):
        ir, log = opt(text, "--course-solve", "--course-replace", *flags)
        assert ("known final lhs=below" in log) == (name != "opaque")
        assert "border final lhs=any" in log
        assert ir.count("arith.cmpi") == (2 if name == "opaque" else 1)
        report.append(name + "\n" + log)
        save(name + ".mlir", ir)
        lib = deliver(None, name, ir, [HERE / "library.c"] if name != "inline" else [])
        if name != "inline":
            external[name] = (lib, log)
        for x in X:
            invoke(lib, "known", (x,), 1, types=[I])
            invoke(lib, "border", (x,), int(x < 100), types=[I])
    save("library.txt", "\n".join(report))
    library_values(external["opaque"][0])

    # Cross the solver configuration with the binding of the callee. The
    # local identity is never linked with the external implementation.
    rows = ["callee intra library99 comparison known(120)"]
    for local in (False, True):
        binding = "local" if local else "external"
        for intra in (False, True):
            for summary in (False, True):
                if not local and not intra:
                    lib, log = external["contract" if summary else "opaque"]
                else:
                    flags = ["--course-intra"] if intra else []
                    if summary:
                        flags.append("--course-library99")
                    text = read("local-clip") if local else calls
                    ir, log = opt(text, "--course-solve", "--course-replace", *flags)
                    tag = f"{binding}-{int(intra)}-{int(summary)}"
                    lib = deliver(None, tag, ir, [] if local else [HERE / "library.c"])
                expected = "keep" if local or not summary else "proved"
                line = next(s for s in log.splitlines() if s.startswith("known final "))
                assert line.endswith(" " + expected), line
                ret, _ = invoke(lib, "known", (120,), int(not local), types=[I])
                rows.append(f"{binding} {int(intra)} {int(summary)} {expected} {ret}")
    save("library-scope.txt", "\n".join(rows))


def programs():
    global count
    text = (HERE / "inputs/decide.toy").read_text()
    cases = {
        "decide": text,
        "border": text.replace("99", "100"),
        "unknown": text.replace("        if t < 0 { t = 0 }\n        if t > 7 { t = 7 }\n", ""),
        **{k: (HERE / f"inputs/{k}.toy").read_text() for k in ("effect", "constant")},
    }
    log = []
    for key, src in cases.items():
        program = compile_source(src, key)
        stage = OUT / key
        high = (stage / "high.mlir").read_text()
        fast = (stage / "fast.mlir").read_text()
        assert high.count("my.clamp") == dict(decide=2, border=2, unknown=1).get(key, 0)
        assert ("404" in fast) == (key in ("border", "unknown"))
        save(key + "-high.mlir", high)
        if key in ("decide", "border", "unknown"):
            for file in ("fast.mlir", "proof.txt"):
                save(key + "-" + file, (stage / file).read_text())
        if key == "decide":
            save("decide-tree.mlir", (stage / "tree.mlir").read_text())
            for file in ("converted.mlir", "host.mlir", "llvm.mlir", "host.ll"):
                save("fast-" + file, (stage / "fast" / file).read_text())
            save("base-host.ll", (stage / "base/host.ll").read_text())
            missing = subprocess.run(["cc", "-shared", "-Wl,-z,defs", stage / "fast/code.o",
                                      "-o", stage / "missing.so"], capture_output=True, text=True)
            assert missing.returncode and "outside" in missing.stderr
        for flag in (0, 1, 2, -2):
            for x in X:
                got = observe(program, flag, x)
                count += 2
                if x == 120 and flag >= 0:
                    log.append(f"{key}({flag},{x}) tree = base = fast {got}")
        if key == "border":
            bad, n = re.subn(r"arith.cmpi slt, [^\n]+", "arith.constant true", high)
            assert n == 1
            ir, _ = opt(bad, "--canonicalize", "--course-convert")
            lib = deliver("decide", "mistake", ir)
            good = observe(program, 0, 120)
            count += 2
            bad = invoke(lib, "decide", (0, 120), 100, [120, 100])
            assert good == (100, [120, 404])
            log.append(f"border(0,120) forced true {bad}")
    for bad in (text.replace("return t", "return t + 1"),
                text.replace("return t", "while c { t = 2 }\n    return t")):
        try:
            source(bad)
        except ValueError:
            continue
        raise AssertionError("accepted unsupported operator")
    save("execution.txt", "\n".join(log))


def reload_same_directory():
    # A Python session can keep both old libraries and call either revision.
    global count
    text = (HERE / "inputs/decide.toy").read_text()
    prior = compile_source(text, "repeat")
    current = compile_source(text.replace("99", "100"), "repeat")
    identity = compile_source("fn plain(c: bool, x: i32) -> i32 { return x }", "repeat")
    assert (OUT / "repeat/proof.txt").read_text() == ""
    for program, expected in [(prior, (99, [120, 99])), (current, (100, [120, 404])),
                              (identity, (120, []))]:
        actual = observe(program, 0, 120)
        assert actual == expected
        count += 2


def comparable(name, text):
    if name == "bridges.txt":
        # Either of the two old readers can be diagnosed first. Preserve the
        # actual diagnostic in each file, ignore only this pair of SSA numbers.
        return text.replace("live user here: %6 = my.as_int %5 : <-4, 7>",
                            "live user here: %3 = my.as_int %2 : <-4, 7>")
    return text


def review():
    pairs_log = (REF / "pairs.txt").read_text()
    assert "normal probe(1,20) -> (-2, [42, 5])" in pairs_log
    assert "swap probe(1,20) -> (2, [42, 5])" in pairs_log
    assert "call" in (REF / "fast-host.ll").read_text()
    events = (REF / "execution.txt").read_text()
    assert "border(0,120) tree = base = fast (100, [120, 404])" in events
    assert "forced true (100, [120, 100])" in events
    scope = (REF / "library-scope.txt").read_text()
    assert "local 1 1 keep 0" in scope and "external 1 1 proved 1" in scope
    notes = (REF / "bridges.txt").read_text()
    assert notes.count("see existing live user here:") == 4
    print(pairs_log + events + scope, end="")
    print("Archived observations only. Use --build for new code.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--compare", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O; the lab checks use assertions.")
    if not args.build:
        if args.compare:
            parser.error("--compare requires --build")
        review()
        return
    subprocess.run(["cmake", "-G", "Ninja", "-S", ROOT, "-B", BUILD,
                    "-DMLIR_DIR=" + str(tools().parent / "lib/cmake/mlir"),
                    "-DCOURSE_WITH_CONVERSION=ON", "-DCMAKE_BUILD_TYPE=Release"], check=True)
    subprocess.run(["cmake", "--build", BUILD, "--target", "course-opt", "from_tree",
                    "-j2"], check=True)
    records = OUT / "records"
    records.mkdir(parents=True, exist_ok=True)
    for test in (targets, paths, boundaries, bridges, selection, pairs, scope, handoffs,
                 library, programs,
                 reload_same_directory):
        test()
        print(test.__name__, "OK")
    print(count, "native calls checked")
    if args.compare:
        for ref in sorted(REF.glob("*.*")):
            actual = (records / ref.name).read_text()
            if comparable(ref.name, ref.read_text()) != comparable(ref.name, actual):
                raise ValueError(f"differs from archive: {ref.name}")
        print("records match")


if __name__ == "__main__":
    main()
