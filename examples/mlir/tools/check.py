"""From examples/mlir/tools: check recorded evidence, or rebuild it on Linux."""
import argparse
import itertools
import os
from pathlib import Path
import re
import subprocess
import sys

from interesting import PATHS, interesting, result

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
OUT = Path("runs")
B = OUT / "build"
LLVM = Path(os.environ.get("LLVM", ".")).resolve()
BIN = LLVM / "bin"
PY = os.environ.get("PYMLIR", sys.executable)


def require(ok, label):
    if not ok:
        raise RuntimeError(label)


def run(*cmd, data=None, error=None, snapshot=None):
    p = subprocess.run(cmd, input=data, text=True, capture_output=True, timeout=45)
    good = p.returncode == 0 if error is None else p.returncode == 1 and error in p.stderr
    require(good, f"{cmd} returned {p.returncode}\n{p.stderr[:1400]}")
    if snapshot:
        save(snapshot, p.stderr)
    return p.stdout if error is None else error


def save(name, text):
    (OUT / name).write_text(text.rstrip() + "\n")


def pipe(stages):
    return f"--pass-pipeline=builtin.module({stages})"


def native(text):
    lowered = run(BIN / "mlir-opt", "--convert-arith-to-llvm",
                  "--convert-func-to-llvm", "--reconcile-unrealized-casts", data=text)
    return int(run(BIN / "mlir-runner", "-e", "lookup", "-entry-point-result=i32", data=lowered))


def signed(value):
    return (value + 2**31) % 2**32 - 2**31


def proof_cases():
    # A second observation, the original inner value, remains live on every input.
    for x, a, s, b, t in itertools.product(
            (17, 2**31 - 1), (0, 2, -2**31), (1, 4), (-1, 2**30), (1, 3)):
        yield (x, a, s, b, t)


def regression():
    funcs = []
    expected = []
    for i, (x, a, s, b, t) in enumerate(proof_cases()):
        funcs.append(f"""func.func @probe{i}() -> i32 {{
          %x = arith.constant {x} : i32
          %a = "my.advance"(%x) {{count = {a} : i32, step = {s} : i32}} : (i32) -> i32
          %b = "my.advance"(%a) {{count = {b} : i32, step = {t} : i32}} : (i32) -> i32
          %o = arith.addi %a, %b : i32
          return %o : i32
        }}""")
        expected.append(signed(2 * (x + a*s) + b*t))
    counts = []
    for label in ("direct", "fault", "repair"):
        text = run(B / "opt2", pipe(PATHS[label]), data="\n".join(funcs))
        observed = [result(text, "probe" + str(i)) for i in range(len(funcs))]
        require(None not in observed, label)
        counts.append(sum(a != b for a, b in zip(observed, expected)))
    require(counts[0] == counts[2] == 0 and counts[1] > 0, counts)
    return f"{len(funcs)} shared-use cases; direct/fault/repair mismatches {counts}"


def debug():
    opt = B / "opt2"
    notes = run(PY, "shrink.py")
    small = OUT / "small.mlir"
    require(interesting(small), "reduced input")
    bypass = run(opt, small, "--canonicalize")
    save("adjacent.mlir", bypass)
    require(not interesting(OUT / "adjacent.mlir"), "lost prefix")
    require(not interesting("old.mlir"), "missing field")
    for label, stages in PATHS.items():
        text = run(opt, small, pipe(stages))
        value = result(text)
        require(value == (18 if label == "fault" else 24) and native(text) == value, label)
        notes += f"{label} folded={value} JIT={value}\n"
    for name, stages in [
        ("mixed", "canonicalize,my-mix"),
        ("combined", "canonicalize,my-combine,canonicalize"),
        ("expanded", "canonicalize,my-combine,canonicalize,my-expand"),
    ]:
        save(name + ".mlir", run(opt, small, pipe(stages)))
    combined = (OUT / "combined.mlir").read_text()
    require(combined.count('"my.advance"') == 1 and
            re.search(r'(%\w+) = "my.advance".*count = 7 : i32, step = 1 : i32.*\n\s*return \1 : i32',
                      combined), "optimization missing")
    snapshot = OUT / "snapshot.mlir"
    run(opt, small, pipe(PATHS["fault"]), "--mlir-generate-reproducer=" + str(snapshot))
    replay = run(opt, snapshot, "--run-reproducer")
    direct = run(opt, snapshot, pipe(PATHS["direct"]))
    require(result(snapshot.read_text()) == result(replay) == result(direct) == 18, "snapshot")
    notes += "snapshot before/replay/direct 18/18/18\n"
    save("debug.txt", notes + regression())


def edit():
    file = OUT / "expanded.mlir"
    c = run(B / "edit-c", "--trace-edit", data=file.read_text(), snapshot="c-before.mlir")
    cpp = run(B / "edit-cxx", file, "--trace-edit", snapshot="cxx-before.mlir")
    script = run(PY, "edit.py", file, "--trace-edit", snapshot="python-before.mlir")
    audit = run(PY, "check_edit.py")
    notes, module = script.split("module {", 1)
    require(c.strip() == cpp.strip() == ("module {" + module).strip(), "edit mismatch")
    require(result(c) == native(c) == 25, "edited")
    save("edit.txt", notes + audit + "C, C++, Python agree after folding\n" + c)


def version():
    v1, v2 = B / "opt1", B / "opt2"
    notes = [run(v2, "--version").split("version ")[1].splitlines()[0]]
    for v, src, fmt in [(1, "old.mlir", 0), (1, "old.mlir", 1),
                        (1, "old.mlir", 6), (2, OUT / "small.mlir", 6),
                        (2, OUT / "small.mlir", 5)]:
        bytecode = OUT / f"my{v}-format{fmt}.bc"
        run(B / f"opt{v}", src, "--emit-bytecode", f"--emit-bytecode-version={fmt}", "-o", bytecode)
        raw = bytecode.read_bytes()
        prefix = raw[:16]
        require(prefix[:5] == b"ML\xefR" + bytes([2*fmt + 1]), prefix)
        notes.append(f"writer my{v} format{fmt}: {prefix.hex(' ')}")
        if fmt == 6:
            # Fixed examples only: four dialects, "my" at string ID 3.
            start = raw.index(0, 5) + 1
            record = raw[start:start + 10]
            require(record[:1] == b"\x01" and record[1] & 1 and
                    record[2:9] == bytes.fromhex("09 01 05 09 0f 07 03") and
                    record[9] == 2*v + 1 and b"builtin\0func\0arith\0my\0" in raw, record)
            notes.append(f"  dialect @{start}: {record.hex(' ')}")
        for reader in (1, 2):
            tool = B / f"opt{reader}"
            if v > reader:
                error = run(tool, bytecode, error="unsupported my schema 2 for reader 1")
                notes.append("  my1: " + error)
                continue
            if fmt == 0 and reader == 2:
                error = run(tool, bytecode, error="schema 2 requires a positive step")
                notes.append("  my2: " + error)
                continue
            restored = run(tool, bytecode)
            if (v, reader) == (1, 2):
                save("upgraded.mlir", restored)
            value = result(run(tool, bytecode, "--my-expand", "--canonicalize"))
            require(value == (19 if v == 1 else 24), "decoded")
            notes.append(f"  my{reader}: {value}")
    notes.append("old text: " + run(v2, "old.mlir", error="schema 2 requires a positive step"))
    notes.append("write: " + run(v2, OUT / "small.mlir", "--emit-bytecode",
                                 "--emit-bytecode-version=7", "-o", OUT / "seven.bc",
                                 error="unsupported version requested 7"))
    table = Path("table.mlir").read_text()
    for name, text in [("full", table), ("key", table.split("{-#")[0])]:
        bc = OUT / (name + ".bc")
        run(v2, "--emit-bytecode", "-o", bc, data=text)
        read = run(v2, bc)
        require("dense_resource<steps>" in read, name)
        payload = "0x040000000400000001000000" in read
        require(payload == (name == "full"), name)
        if name == "full":
            data = run(B / "resource", bc).strip()
            require(data == "4 1", name)
        else:
            data = run(B / "resource", bc, error="missing steps data")
        notes.append(f"{name}: handle=True blob={payload} consumer={data}")
    save("versions.txt", "\n".join(notes))

def registration():
    opt = BIN / "mlir-opt"
    small = (OUT / "small.mlir").read_text()
    lib = B / "Advance.so"
    dialect = f"--load-dialect-plugin={lib}"
    passes = f"--load-pass-plugin={lib}"
    dynamic = "--irdl-file=dynamic.mlir"
    loose = "--allow-unregistered-dialect"
    lower = pipe("my-expand,canonicalize")
    states = run(B / "registry").splitlines()
    require(states == ["available=0 loaded=0 op=0", "available=1 loaded=0 op=0",
                       "available=1 loaded=1 op=1", "arith before=0 after=1"], "registry")
    notes = states
    for label, args, diagnostic in [
        ("neither", [], "unregistered dialect"),
        ("dialect only + pipeline", [dialect, lower], "does not refer to a registered pass"),
        ("passes only + pipeline", [passes, lower], "unregistered dialect"),
        ("IRDL + passes", [dynamic, passes, lower], "requires the static my.advance"),
        ("unknown + passes", [loose, passes, lower], "requires the static my.advance"),
    ]:
        notes.append(label + ": " + run(opt, *args, data=small, error=diagnostic))
    require(result(run(opt, dialect, passes, lower, data=small)) == 24, "two callbacks")
    notes.append("dialect + passes: 24")
    dead = Path("discard.mlir").read_text()
    for label, flag in [("unknown", loose), ("IRDL", dynamic), ("static", dialect)]:
        left = run(opt, flag, "--canonicalize", data=dead).count('"my.advance"')
        require(left == (1 if label == "static" else 2), label)
        for rule in ("my-mix", "my-combine"):
            prefix = pipe(f"canonicalize,{rule},canonicalize")
            merged = run(opt, flag, passes, prefix, data=small)
            require(merged.count('"my.advance"') == (1 if label == "static" else 2),
                    f"{label}: {rule}")
            if label != "static":
                require(merged == run(opt, flag, "--canonicalize", data=small),
                        f"{label} changed by {rule}")
        notes.append(f"{label} mix/combine: " + ("applied" if label == "static" else "skipped"))
        bad = small.replace("step = 4", "step = 0")
        if label == "static":
            status = run(opt, flag, data=bad, error="requires a positive step")
        else:
            run(opt, flag, data=bad)
            status = "accepted"
        notes.append(f"{label} dead: {left} advances; step=0: {status}")
    save("same.mlir", Path("dynamic.mlir").read_text().replace('"step" = %s', '"step" = %n'))
    # IRDL may visit the two dictionary attributes in either order.
    test = subprocess.run([opt, "--irdl-file=runs/same.mlir"], input=small,
                          capture_output=True, text=True, timeout=10)
    conflict = re.search(r"expected '(\d+) : i32' but got '(\d+) : i32'", test.stderr)
    require(test.returncode == 1 and conflict and set(conflict.groups()) == {"2", "4"}, test.stderr)
    notes.append("shared: 2 : i32 and 4 : i32 conflict")
    run(opt, "--irdl-file=runs/same.mlir",
        data=small.replace("step = 4", "step = 2").replace("count = -1", "count = 1"))
    notes.append("missing: " + run(opt, dynamic, "old.mlir", error='attribute "step" is expected'))
    # Same writer and program. Only the container format changes.
    plain, tagged = OUT / "my1-format0.bc", OUT / "my1-format6.bc"
    generic = run(opt, loose, plain)
    require(generic == run(opt, loose, "old.mlir") and '"my.advance"' in generic
            and "step" not in generic, "unexpected format 0 payload")
    notes.append("unknown v1 format0: generic operation without step")
    notes.append("IRDL v1 format0: " + run(opt, dynamic, plain, error='attribute "step" is expected'))
    notes.append("static v1 format0: " + run(opt, dialect, plain, error="schema 2 requires a positive step"))
    for label, flag in [("unknown", loose), ("IRDL", dynamic)]:
        notes.append(label + " v1 format6: " + run(opt, flag, tagged,
                                                error="does not implement the bytecode interface"))
    require("step = 1 : i32" in run(opt, dialect, tagged), "missing upgraded step")
    require(result(run(opt, dialect, passes, lower, tagged)) == 19, "plugin upgrade")
    notes.append("static v1 format6: step=1; with passes: 19")
    save("plugins.txt", "\n".join(notes))


def records(folder):
    get = lambda name: (folder / name).read_text()
    trace = get("debug.txt")
    require(trace.count("accept") == 2 and "bypass +0 reject" in trace, "edits")
    for name, expected in zip(PATHS, [24, 24, 18, 24]):
        require(f"{name} folded={expected} JIT={expected}" in trace, name)
    small = get("small.mlir")
    require(small.count("func.func") == 1 and "arith.addi" in small, "small")
    require("arith.addi" not in get("adjacent.mlir"), "adjacent")
    require("count = 1 :" in get("mixed.mlir"), "fault")
    require("count = 7 :" in get("combined.mlir"), "combine")
    require("arith.constant 7 :" in get("expanded.mlir"), "expanded")
    require(result(get("edit.txt")) == 25 and "saved function invalid" in get("edit.txt"), "edit")
    for editor, state in (("c", "unused"), ("cxx", "unused"), ("python", "erased")):
        require(f"{editor}: return <- addi(17, 8); 7 {state}" in get("edit.txt"), editor)
    for reason in ("expected ordered inputs 17, 8", "return does not use the addition"):
        require(f"rejected before folding: {reason}; folded=25" in get("edit.txt"), reason)
    for version in (1, 2):
        require(f"0f 07 03 {2 * version + 1:02x}" in get("versions.txt"), "dialect version")
    require("my2: schema 2 requires a positive step" in get("versions.txt"), "format 0")
    require("step = 1 :" in get("upgraded.mlir") and
            get("versions.txt").count("unsupported my schema") == 2, "versions")
    require("IRDL dead: 2" in get("plugins.txt") and "static dead: 1" in get("plugins.txt"),
            "effects")
    for row in ("unknown v1 format0: generic operation without step",
                'IRDL v1 format0: attribute "step" is expected',
                "static v1 format0: schema 2 requires a positive step",
                "unknown v1 format6: does not implement the bytecode interface",
                "IRDL v1 format6: does not implement the bytecode interface",
                "static v1 format6: step=1; with passes: 19"):
        require(row in get("plugins.txt"), row)
    cases = list(proof_cases())
    bad = sum(signed(a*(s-t)) != 0 for x, a, s, b, t in cases)
    require(f"{len(cases)} shared-use cases; direct/fault/repair mismatches [0, {bad}, 0]" in trace,
            "modular model")
    print(f"{folder}: {bad}/{len(cases)} observable discrepancies predicted; evidence consistent")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--compare", action="store_true")
    args = parser.parse_args()
    if args.compare and not args.build:
        parser.error("--compare requires --build")
    if not args.build:
        records(Path("results"))
        return
    require("20.1.8" in run(BIN / "mlir-opt", "--version"), "expected LLVM 20.1.8")
    subprocess.run(["cmake", "-G", "Ninja", "-S", ".", "-B", B,
                    f"-DMLIR_DIR={LLVM}/lib/cmake/mlir", "-DCMAKE_C_COMPILER=/usr/bin/clang",
                    "-DCMAKE_CXX_COMPILER=/usr/bin/clang++", "-DCMAKE_BUILD_TYPE=Release"], check=True)
    subprocess.run(["cmake", "--build", B, "-j2"], check=True)
    debug()
    edit()
    version()
    registration()
    records(OUT)
    if args.compare:
        for path in sorted(Path("results").iterdir()):
            require((OUT / path.name).read_bytes() == path.read_bytes(), path)
        print("matched archived records")


if __name__ == "__main__":
    main()
