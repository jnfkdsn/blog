"""Run after rebuilding course-opt with the extra model in MLIR section 19.5."""
import ctypes as ct
import os
from pathlib import Path
import sys

import check as lab

sys.path.insert(0, str(lab.ROOT.parent / "ir-construction"))
import run as cpu


def main():
    if not __debug__:
        raise SystemExit("enable Python assertions")
    bin_dir = Path(os.environ["LLVM"]).resolve() / "bin"
    cpu.OUT = cpu.RUN = lab.BUILD / "guided"
    cpu.OUT.mkdir(parents=True, exist_ok=True)
    probe = lab.run(lab.OPT, "--help").stdout
    if "--my-model" not in probe or "=coarse" not in probe:
        raise SystemExit("Missing coarse model. Follow section 19.5 and rebuild course-opt.")
    # The raw entry makes an accidental change to the clamp itself observable.
    source = lab.read("bounds").split("func.func @border")[0]
    raw = source.split("  %c =")[0].replace("@known", "@raw") + "  return %a : i32\n}\n"
    cases = [(-3, -2), (98, 98), (99, 100), (100, 100), (2**31 - 1, 2**31 - 1)]
    for hi, rounded in cases:
        text = (source + raw).replace("upper = 99", f"upper = {hi}")
        for mode, bound in (("exact", hi), ("coarse", rounded)):
            result = lab.opt(text, "--my-model=" + mode, "--my-report", "--my-use-bound")
            assert result.stderr.count(f"bounds=[-4,{bound}]") == 2, result.stderr
            count = result.stdout.count("arith.cmpi")
            assert count == int(bound >= 100), result.stdout
            expanded = lab.opt(result.stdout, "--my-expand").stdout
            assert "my." not in expanded
            lib = cpu.compile_cpu(bin_dir, f"{mode}_{hi}", expanded, keep_cf=False)
            for x in (-2**31, -5, -3, 98, 99, 100, 101, 2**31 - 1):
                value = min(max(x, -4), hi)
                results = {}
                for name, ref in (("raw", value), ("known", int(value < 100))):
                    actual = cpu.observe(lib, name, x, types=[ct.c_int32])
                    assert actual == (ref, []), (mode, hi, name, x, actual, ref)
                    results[name] = actual[0]
                if x == 100:
                    print(f"{mode:6} hi={hi} upper={bound} cmp={count} "
                          f"raw(100)={results['raw']} known(100)={results['known']}")


if __name__ == "__main__":
    main()
