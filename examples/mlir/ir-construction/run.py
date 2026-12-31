"""Reproduce the first five chapters on Linux x86-64, LLVM/MLIR 20.1.8."""
import argparse
import ctypes as ct
from itertools import product
import json
from pathlib import Path
import platform
import re
import subprocess

HERE = Path(__file__).resolve().parent
RUN = HERE / "runs"
BUILD = RUN / "build"
OUT = RUN / "results"


def run(*cmd, ir=None, error=None):
    p = subprocess.run(cmd, cwd=HERE / "inputs", input=ir, text=True, capture_output=True)
    if error is None and not p.returncode:
        return p.stdout
    if error and p.returncode and error in p.stderr:
        return p.stderr.splitlines()[0]
    raise RuntimeError(f"{cmd!r}\n{p.stdout[-2000:]}\n{p.stderr[-2000:]}")


def save(name, data):
    (OUT / name).write_text(data.rstrip() + "\n", encoding="utf-8")


def check_same_target(bin_dir, lowered, llvm):
    """Keep both sides of the export, then isolate the LLVM verifier's rule."""
    dialect = re.search(r"  llvm.func @same_target\(.*?\n  }", lowered, re.S).group()
    exported = re.search(r"define i32 @same_target\(.*?\n}", llvm, re.S).group()
    assert re.search(r"llvm.cond_br %\w+, \^(\w+)\(.*?\), \^\1\(", dialect)
    yes, no = re.search(r"br i1 %\w+, label (%\w+), label (%\w+)", exported).groups()
    assert yes != no and f"br label {yes}" in exported
    wrong = """define i32 @duplicate(i1 %c, i32 %a, i32 %b) {
entry:
  br i1 %c, label %join, label %join
join:
  %v = phi i32 [ %a, %entry ], [ %b, %entry ]
  ret i32 %v
}"""
    cmd = (bin_dir / "llc", "-o", "-")
    error = run(*cmd, ir=wrong, error="different incoming values")
    run(*cmd, ir=wrong.replace("[ %b,", "[ %a,"))
    save("same-target.txt", "\n\n".join([dialect, exported, wrong, error,
                                          "Repeating %a on both edges: accepted."]))


def compile_cpu(bin_dir, name, ir, tensor=False, keep_cf=True):
    """Keep only the textual IR and a local shared object, never execute the negative inputs."""
    libraries = []
    if tensor:
        ir = run(bin_dir / "mlir-opt",
                 "--one-shot-bufferize=bufferize-function-boundaries "
                 "function-boundary-type-conversion=identity-layout-map",
                 "--cse", "--canonicalize", "--buffer-deallocation-pipeline",
                 "--convert-bufferization-to-memref", "--convert-linalg-to-loops",
                 "--expand-strided-metadata", "--lower-affine", "--verify-each", ir=ir)
        lib = str(bin_dir.parent / "lib")
        libraries = ["-L" + lib, "-Wl,-rpath," + lib, "-lmlir_c_runner_utils"]
    cfg = run(bin_dir / "mlir-opt", "--convert-scf-to-cf", "--verify-each", ir=ir)
    if keep_cf and not tensor:
        save(name + "-cf.mlir", cfg)
    # Keep i1 within MLIR. Call through an i32 wrapper across the host ABI.
    wrappers = []
    for func in re.findall(r"func.func @(\w+)\(%\w+: i1,", cfg):
        wrappers.append(f"""
  func.func @host_{func}(%flag: i32, %x: i32) -> i32 {{
    %zero = arith.constant 0 : i32
    %c = arith.cmpi ne, %flag, %zero : i32
    %r = func.call @{func}(%c, %x) : (i1, i32) -> i32
    return %r : i32
  }}""")
    if wrappers:
        cfg = cfg.rstrip()[:-1] + "".join(wrappers) + "\n}\n"
    lowered = run(bin_dir / "mlir-opt", "--convert-to-llvm", "--reconcile-unrealized-casts",
                  "--verify-each", ir=cfg)
    llvm = run(bin_dir / "mlir-translate", "--mlir-to-llvmir", ir=lowered)
    if name == "choices":
        check_same_target(bin_dir, lowered, llvm)
    if name.startswith("source-"):
        save(name + ".ll", llvm)
    obj = RUN / (name + ".o")
    lib = RUN / (name + ".so")
    run(bin_dir / "llc", "-O0", "-filetype=obj", "-relocation-model=pic", "-o", obj, ir=llvm)
    # Bind definitions in this test library locally (notably @step and @advance).
    run("cc", "-shared", "-fPIC", "-Wl,-Bsymbolic-functions", obj, HERE / "src/runtime.c", *libraries, "-o", lib)
    return ct.CDLL(str(lib))


def observe(lib, name, *args, types=None):
    if types is None:
        name, types = "host_" + name, (ct.c_int32, ct.c_int32)
    fn = getattr(lib, name)
    fn.argtypes = types
    fn.restype = ct.c_int32
    lib.reset.restype = None
    lib.reset()
    result = fn(*args)
    n = lib.calls()
    if not 0 <= n <= 64:
        raise ValueError("event buffer exceeded")
    lib.argument.argtypes, lib.argument.restype = [ct.c_int,], ct.c_int32
    return result, [lib.argument(i) for i in range(n)]


def check_construction(bin_dir, built, commuted):
    """Compare three properties of an IR: identity, structure and behaviour."""
    wrong = run(BUILD / "build", "--return-x")
    save("return-x.mlir", wrong)
    original = "../runs/results/add.mlir"
    identity = run(BUILD / "identity", "objects.mlir", original)
    compared = run(BUILD / "identity", "objects.mlir", OUT / "return-x.mlir")
    swapped = run(BUILD / "identity", "objects.mlir", RUN / "commuted.mlir")
    assert [line.split() for line in identity.splitlines()] == [
        "handle context=1 type=1 func=1 arg=1 structure=1".split(),
        "local context=1 type=1 func=0 arg=0 structure=1".split(),
        "remote context=0 type=0 func=0 arg=0".split(),
        "file context=1 type=1 func=0 arg=0 structure=1".split()]
    # Compare whole functions in 20.1.8, not two additions sharing their inputs.
    assert compared.strip().endswith("structure=0") and swapped.strip().endswith("structure=0")
    save("identity.txt", "objects.mlir vs add.mlir\n" + identity +
         "\nobjects.mlir vs return-x.mlir\n" + compared +
         "\nobjects.mlir vs commuted.mlir\n" + swapped)

    placed = run(BUILD / "placement", original)
    assert re.findall(r"in-block=(\d) uses\(y\)=(\d)", placed) == [
        ("1", "1"), ("1", "3"), ("1", "2"), ("0", "2"), ("1", "2")]
    assert "before-return=1 def-before-user=1" in placed
    save("placement.mlir", placed)
    save("late.txt", run(BUILD / "placement", original, "--late",
                         error="does not dominate this use"))

    # Each add_one is compiled into its own library.
    add = compile_cpu(bin_dir, "add", built)
    changed = compile_cpu(bin_dir, "ret_x", wrong, keep_cf=False)
    reverse = compile_cpu(bin_dir, "commuted", commuted, keep_cf=False)
    twice = compile_cpu(bin_dir, "twice", placed, keep_cf=False)
    rows = [f"{'x':>12} {'add_one':>12} {'return-x':>12} {'commuted':>12} {'double_next':>12}"]
    for x in [10, 0, -3, 2**31 - 2, -(2**31) + 1]:
        ok = observe(add, "add_one", x, types=(ct.c_int32,))
        bad = observe(changed, "add_one", x, types=(ct.c_int32,))
        rev = observe(reverse, "add_one", x, types=(ct.c_int32,))
        assert ok == rev == (x + 1, []) and bad == (x, [])
        doubled = "-"
        if -(2**31) <= 2 * (x + 1) < 2**31:
            result = observe(twice, "double_next", x, types=(ct.c_int32,))
            assert result == (2 * (x + 1), [])
            doubled = str(result[0])
        rows.append(f"{x:12} {ok[0]:12} {bad[0]:12} {rev[0]:12} {doubled:>12}")
    save("calls.txt", "\n".join(rows))


def exercise(bin_dir, pair):
    choice = compile_cpu(bin_dir, "choose", pair)
    variants = compile_cpu(bin_dir, "choices", (HERE / "inputs" / "choices.mlir").read_text())
    regions = compile_cpu(bin_dir, "regions", (HERE / "inputs" / "regions.mlir").read_text())
    values = [10, 0, -3, 2**31 - 2, -(2**31) + 1]
    rows = []
    for x, cond in product(values, [True, False]):
        expected = x + int(cond)
        row = {"x": x, "cond": cond}
        for name in ("choose_increment", "choose_scf"):
            got = observe(choice, name, cond, x)
            assert got == (expected, [])
            row[name] = got[0]
        for name, lib in (("adjust", variants), ("local", regions)):
            got = observe(lib, name, cond, x)
            assert got == (x + (1 if cond else -1), [])
            row[name] = got[0]
        assert observe(variants, "both", cond, x) == (expected, [x])
        for name in ("early_cf", "early_scf", "too_early"):
            got = observe(variants, name, cond, x)
            assert got == (x, [x] if not cond or name == "too_early" else [])
            row[name] = {"returned": got[0], "calls": got[1]}
        rows.append(row)
    save("paths.json", json.dumps(rows, indent=2))
    for a, b in product(values, repeat=2):
        assert observe(variants, "same_target", a, b,
                       types=(ct.c_int32, ct.c_int32)) == (min(a, b), [])

    log = ["tag  expected  observed"]
    for tag in [-1, 0, 1, 2, 3, 2**32]:
        expected = {0: 7, 2: 14}.get(tag, 6)
        got, calls = observe(regions, "by_tag", tag, 7, types=(ct.c_int64, ct.c_int32))
        # Record the known truncation separately. Do not treat it as source semantics.
        assert not calls and got == (7 if tag == 2**32 else expected)
        log.append(f"{tag:>10}  {expected:>2}  {got:>2}")
    save("switch.txt", "\n".join(log))


def main(prefix):
    if not __debug__ or platform.system() != "Linux" or platform.machine() != "x86_64":
        raise SystemExit("Use Python without -O on Linux x86-64 for this CPU experiment.")
    OUT.mkdir(exist_ok=True, parents=True)
    bin_dir = prefix / "bin"
    opt = bin_dir / "mlir-opt"
    version = run(opt, "--version")
    if "20.1.8" not in version:
        raise SystemExit("These snapshots and the index_switch counterexample target 20.1.8.")
    run("cmake", "-S", HERE, "-B", BUILD, "-G", "Ninja",
        "-DMLIR_DIR=" + str(prefix / "lib/cmake/mlir"))
    run("cmake", "--build", BUILD, "-j2")
    for schedule, output in [("tile-only", "tile-only"), ("tile", "tiled")]:
        tiled = run(opt, "product.mlir",
                    f"--transform-preload-library=transform-library-paths={schedule}.mlir",
                    "--transform-interpreter", "--canonicalize", "--cse", "--verify-each")
        assert tiled.count("scf.for") == 2 and tiled.count("linalg.matmul") == 1
        assert (tiled.index("linalg.matmul") < tiled.index("scf.for")) == (schedule == "tile-only")
        save(output + ".mlir", tiled)
    generic = run(opt, "--mlir-print-op-generic", "objects.mlir")
    save("objects-generic.mlir", generic)
    save("objects-printed.mlir", run(opt, ir=generic))
    observed = run(BUILD / "inspect", "objects.mlir")
    assert observed == run(BUILD / "inspect", OUT / "objects-generic.mlir")
    assert observed == run(BUILD / "inspect", OUT / "objects-printed.mlir")
    assert "uses=2 users=2 distinct=1" in observed
    assert observed.count("[i32 one]") == 1
    # Neither a suggestive spelling nor the operand's position determines its definition.
    misleading = (HERE / "inputs" / "objects.mlir").read_text().replace("constant 1", "constant 2")
    (RUN / "misleading.mlir").write_text(misleading)
    assert "[i32 one]" not in run(BUILD / "inspect", RUN / "misleading.mlir")
    commuted = (HERE / "inputs" / "objects.mlir").read_text().replace("%x, %one", "%one, %x")
    (RUN / "commuted.mlir").write_text(commuted)
    assert "operand 0 <- arith.constant result 0 [i32 one]" in run(
        BUILD / "inspect", RUN / "commuted.mlir")
    save("slots.txt", observed)
    built = run(BUILD / "build")
    save("add.mlir", built)
    check_construction(bin_dir, built, commuted)
    debug = run(BUILD / "build", "--locations")
    save("locations.mlir", debug)
    run(opt, ir=debug)
    assert 'loc("add.toy":2:18)' in debug
    source = (HERE / "inputs" / "add.toy").read_text().splitlines()
    assert source[1][17] == "+" and source[1][19] == "1" and source[2][2:] == "return y"
    pair = run(BUILD / "choose")
    save("choose.mlir", pair)
    choices = run(BUILD / "inspect", OUT / "choose.mlir")
    assert choices.count("argument 1: uses=2 users=2 distinct=2") == 2
    assert choices.count("operand 1 <- arith.constant result 0 [i32 one]") == 2
    save("choose-slots.txt", choices)
    errors = [
        run(BUILD / "build", "--unfinished", error="block with no terminator"),
        run(opt, "bad.mlir", error="does not dominate this use"),
        run(opt, ir=pair.replace("scf.yield", "func.return", 1), error="expects parent op"),
        run(opt, "regions.mlir", "--one-shot-bufferize=bufferize-function-boundaries",
            error="without unique scf.yield"),
    ]
    mixed = subprocess.run([BUILD / "build", "--mixed-width"], text=True,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    assert mixed.returncode == 1 and mixed.stdout.startswith("before verify: i32, i64 -> i32\n")
    assert "requires the same type for all operands and results" in mixed.stdout
    errors.append(mixed.stdout.strip())
    save("diagnostics.txt", "\n".join(errors))
    exercise(bin_dir, pair)
    print(version.strip())
    print("OK: identity, placement, object/print round trip, two schedules, six expected rejections.")
    print("CPU: 5 increments vs return-x and commuted, 3 doubles after increment,")
    print("10 input pairs x 8 functions, 25 signed comparisons,")
    print("5 ordinary tags and one reproduced wide-tag mismatch. Results in runs/results/.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("prefix", type=Path, help="LLVM/MLIR build or installation directory")
    main(parser.parse_args().prefix.resolve())
