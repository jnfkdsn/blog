"""Chapter 9–14 worked examples. All local products live under runs/."""
import argparse
import ctypes as ct
from itertools import product
import os
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ENTRY = HERE.parent / "ir-construction"
sys.path.insert(0, str(ENTRY))
from unit import Source, Parser, encode_trees, tree
import run as cpu

RUN = HERE / "runs"
BUILD = RUN / "build"
OUT = RUN / "results"
OPT = BUILD / "course-opt"


def run(*args, text="", ok=True):
    result = subprocess.run(args, input=text, capture_output=True, text=True, timeout=90)
    if (result.returncode == 0) != ok or result.returncode < 0:
        raise RuntimeError((args, result.returncode, result.stderr[-1400:]))
    return result


def save(name, content):
    (OUT / name).write_text(content.rstrip() + "\n")


def pipeline(passes, text, ok=True):
    return run(OPT, "--mlir-disable-threading", "--verify-each",
               f"--pass-pipeline=builtin.module(func.func({passes}))", text=text, ok=ok)


def updates(bin_dir):
    initial = (ENTRY / "inputs/update.toy").read_text()
    report = []
    for increment in (0, 1):
        src = initial.replace("x + 1", f"x + {increment}").replace("return x", "return x + x")
        parser = Parser(src)
        trees = Source(src).bind(parser.file())
        assert not parser.errors and list(trees) == ["update"]
        for mode in ("cf", "scf"):
            key = f"{mode}-{increment}"
            ir = run(BUILD / "from_tree", mode, text=encode_trees(trees)).stdout
            direct = pipeline("course-direct", ir).stdout
            pattern = pipeline("course-pattern", ir).stdout
            assert ir.count("arith.addi") == 2
            for out in (direct, pattern):
                assert out.count("arith.addi") == 1 + increment
                assert out.count("call @outside(") == 1
            if mode == "cf":
                split = run(BUILD / "objects", "split", "-", text=ir).stdout
                assert split.count(" : i32, i32)") == 2
                missing = run(BUILD / "objects", "missing", "-", text=ir, ok=False)
                assert "block" in missing.stderr and "operand" in missing.stderr
            # Negative control: verifier accepts this change, caller must detect it.
            bad, n = re.subn(r"^.*call @outside\(.*\n", "", direct, flags=re.M)
            assert n == 1
            run(bin_dir / "mlir-opt", "--verify-each", text=bad)
            libs = []
            for stage, text in (("input", ir), ("direct", direct), ("pattern", pattern),
                                ("no-event", bad)):
                if stage == "input" or (not increment and stage == "direct"):
                    save(f"{key}-{stage}.mlir", text)
                libs.append(cpu.compile_cpu(bin_dir, f"{key}-{stage}", text, keep_cf=False))
            if mode == "cf":
                split_lib = cpu.compile_cpu(bin_dir, key + "-split", split, keep_cf=False)
            mismatches = [0] * len(libs)
            for c, x in product([False, True], range(-12, 13)):
                y = x + increment * c
                expected = (y+y, [y] if c else [])
                assert tree.run(trees["update"], c, x) == expected
                if mode == "cf":
                    assert cpu.observe(split_lib, "update", c, x) == expected
                for i, lib in enumerate(libs):
                    got = cpu.observe(lib, "update", c, x)
                    assert got[0] == expected[0]
                    mismatches[i] += got != expected
            assert mismatches == [0, 0, 0, 25]
            report.append(f"{key} adds 2 -> {1+increment}, return errors 0, mismatches {mismatches}")
    save("updates.txt", "50 calls each. Order: input, direct, pattern, no-event\n" +
         "\n".join(report))


def objects(bin_dir):
    inspect = BUILD / "objects"
    distance = HERE / "inputs/distance.mlir"
    errors = run(inspect, "late", distance, ok=False).stderr
    assert "does not dominate" in errors
    renamed = run(inspect, "rename", HERE / "inputs/symbol.mlir").stdout
    assert renamed.count("@advance") == 2 and "@step" not in renamed
    uses = run(inspect, "uses", HERE / "inputs/twice.mlir").stdout.splitlines()
    assert sorted(uses) == ["arith.addi[0]", "arith.addi[1]", "func.return[0]"]
    report = []
    for mode in ("move", "clone", "forgot"):
        ir = run(inspect, mode, distance).stdout
        lib = cpu.compile_cpu(bin_dir, mode, ir, keep_cf=False)
        mismatches = 0
        for x, y in product(range(-4, 5), repeat=2):
            value, events = cpu.observe(lib, "distance", x, y, types=[ct.c_int32]*2)
            expected = abs(x) if mode == "move" else abs(x) - abs(y)
            if (x, y) == (-3, 4):
                report.append(f"{mode} (-3, 4) got {value}, expected {expected}")
            assert not events
            mismatches += value != expected
        assert mismatches == (36 if mode == "forgot" else 0)
        report.append(f"{mode} mismatches {mismatches}/81")
    save("objects.txt", "\n".join(report))
    effects = run(inspect, "effects", HERE / "inputs/effects.mlir").stdout
    assert [re.findall(r"=(\d)", row) for row in effects.splitlines()] == [
        list(bits) for bits in ("1110", "1110", "1011", "0011", "0000", "0000", "0000")]
    save("effects.txt", effects)


def speculation(bin_dir):
    opt = bin_dir / "mlir-opt"
    template = (HERE / "inputs/division.mlir").read_text()
    report = []
    for divisor in ("two", "minus", "d"):
        live = template.replace("%x, %two", "%x, %" + divisor)
        moved = run(opt, "--loop-invariant-code-motion", text=live).stdout
        assert moved.count("arith.divsi") == 1
        before = moved.index("arith.divsi") < moved.index("scf.for")
        assert before == (divisor == "two")
        unused = live.replace("addi %q,", "addi %x,")
        dead = run(opt, "--canonicalize", text=unused).stdout
        assert "arith.divsi" not in dead
        report.append(f"divisor %{divisor} live hoisted={before}, unused removed=True")
    save("division.txt", "\n".join(report))


def passes(bin_dir):
    test = HERE / "tests/zeros.mlir"
    for action in ("course-direct", "course-pattern"):
        after = pipeline(action, test.read_text()).stdout
        run(bin_dir / "FileCheck", test, text=after)
        # Hold the number of adds fixed but change the input of one remaining add.
        prefix, boundary = after.split("func.func @boundary")
        wrong, n = re.subn(r"arith.addi (%\w+), (%\w+) : i32",
                           r"arith.addi \2, \2 : i32", boundary, count=1)
        assert n == 1
        wrong = prefix + "func.func @boundary" + wrong
        assert wrong != after
        run(bin_dir / "mlir-opt", "--verify-each", text=wrong)
        run(bin_dir / "FileCheck", test, text=wrong, ok=False)
    ir = (HERE / "inputs/twice.mlir").read_text()
    report = []
    outputs = []
    for order, hits in (("course-pattern", 1), ("course-fold", 0),
                        ("canonicalize,course-pattern", 0),
                        ("course-pattern,canonicalize", 1)):
        result = pipeline(order, ir)
        assert f" hits={hits}\n" in result.stderr
        outputs.append(result.stdout)
        report.append(f"{order}  {result.stderr.strip()}")
    assert len(set(outputs)) == 1
    for middle in ("", "course-direct,", "course-lie,"):
        order = f"course-audit,{middle}course-audit"
        result = pipeline(order, ir, ok="lie" not in order)
        if "lie" in order:
            assert "stale AddCount" in result.stderr
        rows = [s for s in result.stderr.splitlines() if s.startswith("twice ")]
        assert len(rows) == 2 and "build count=2 fresh=2" in rows[0]
        want = {"": "hit count=2 fresh=2", "course-direct,": "build count=1 fresh=1",
                "course-lie,": "hit count=2 fresh=1"}[middle]
        assert want in rows[1]
        report.append(order + "\n  " + "\n  ".join(rows))
    save("pipeline.txt", "\n".join(report))
    save("rules.txt", run(BUILD / "rules").stdout)

    tracked = pipeline("course-track", ir).stderr
    rows = re.findall(r"modified add, block inputs (\d,\d)", tracked)
    assert rows in (["0,1", "1,1"], ["1,0", "1,1"])
    unused = (HERE / "inputs/unused.mlir").read_text()
    kept = ir.replace("constant 0", "constant 1")
    tracked_unchanged = pipeline("course-audit,course-track,course-audit", kept)
    untracked = pipeline("course-audit,course-pattern,course-audit", kept)
    assert tracked_unchanged.stdout == untracked.stdout == pipeline("course-direct", kept).stdout
    assert "hit count=2 fresh=2" in tracked_unchanged.stderr
    assert "changed=0" in tracked_unchanged.stderr and untracked.stderr.count(" build ") == 2
    removed = pipeline("course-audit,course-track,course-audit", unused)
    assert "changed=1" in removed.stderr and "attempts=0 hits=0" in removed.stderr
    assert "build count=0 fresh=0" in removed.stderr
    save("notifications.txt", tracked + "\nkeep, course-pattern\n" + untracked.stderr
         + "\nkeep, course-track\n" + tracked_unchanged.stderr
         + "\nunused, course-track\n" + removed.stderr)

    # Exactly one function changes. Audit performs a separate fresh scan on each request.
    report = []
    for n in (1, 8, 64):
        module = "\n".join(ir.replace("@twice", f"@f{i}").replace("constant 0", "constant 1" if i else "constant 0")
                           for i in range(n))
        for action in ("course-direct", "course-pattern", "course-track"):
            log = pipeline(f"course-audit,{action},course-audit", module).stderr
            builds, hits = log.count(" build "), log.count(" hit ")
            want = (2*n, 0) if action == "course-pattern" else (n+1, n-1)
            assert (builds, hits) == want
            report.append(f"{action} functions={n} requests={2*n} builds={builds} "
                          f"hits={hits} separate_scans={2*n}")
    save("scale.txt", "\n".join(report))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llvm", type=Path, default=os.environ.get("LLVM"))
    ap.add_argument("--skip-build", action="store_true")
    ap.add_argument("--compare", action="store_true", help="compare the chapter records too")
    args = ap.parse_args()
    if not args.llvm or not __debug__:
        ap.error("set LLVM or pass --llvm PREFIX and enable Python assertions")
    prefix = args.llvm.resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    cpu.RUN = RUN
    cpu.OUT = OUT
    if not args.skip_build:
        subprocess.run(["cmake", "-G", "Ninja", "-S", HERE, "-B", BUILD,
                        "-DMLIR_DIR=" + str(prefix / "lib/cmake/mlir"),
                        "-DCMAKE_BUILD_TYPE=Release"], check=True)
        subprocess.run(["cmake", "--build", BUILD, "-j2"], check=True)
    updates(prefix / "bin")
    objects(prefix / "bin")
    speculation(prefix / "bin")
    passes(prefix / "bin")
    if args.compare:
        for ref in sorted((HERE / "results").glob("*.*")):
            if ref.read_text() != (OUT / ref.name).read_text():
                raise AssertionError(f"see runs/results/{ref.name} and results/{ref.name}")
    print("scalar compiler checks passed; see runs/results/")


if __name__ == "__main__":
    main()
