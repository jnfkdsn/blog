"""Observe an independent reduction. No .toy recognition or scheduling here."""
import argparse
from pathlib import Path
import re
import sys
import tempfile

from frontend import HERE
from native import CheckError, check_tools, dump, run
from peak import compile_loops, lower


VALUES = [-3, 12, 5, 2, -7, 14, 4, 19, 3, 29, 1, 34]


def instrument(text, loops):
    # A probe for this exact printed SCF example, not a general-purpose IR editor.
    if text.count("module {") != 1:
        raise CheckError("示例需要一个普通模块")
    text = text.replace("module {", "module {\n  func.func private @peak_group(index, index)")
    pattern = r"scf\.for (%\w+) = %\w+ to %\w+ step (%\w+) \{"
    text, count = re.subn(pattern, r"\g<0>\n      func.call @peak_group(\1, \2) : (index, index) -> ()", text)
    if count != loops:
        raise CheckError("SCF 循环形式已变化，请检查插入位置")
    return text


def test(dest, traced, width):
    obj = compile_loops(dest / "loops.mlir", dest, "-O2")
    run(["llc", "-O2", "-relocation-model=pic", dest / "program.ll", "-o", dest / "program.s"])
    run(["cc", "-std=c11", HERE / "host/unroll.c", obj, "-o", dest / "call"])
    stdin = " ".join(map(str, VALUES)) + "\n"
    (dest / "inputs.txt").write_text(stdin)
    actual = run([dest / "call"], stdin)
    (dest / "actual.txt").write_text(actual)
    lines = actual.splitlines()
    if len(lines) != len(VALUES) + 1:
        raise CheckError("归约调用数不符")
    result = []
    for n, line in enumerate(lines):
        stop = n - n % width
        groups = ([[i, width] for i in range(0, stop, width)] +
                  [[i, 1] for i in range(stop, n)]) if traced else []
        answer = max([2] + VALUES[:n])
        if line.split() != [str(n), *(f"{i}/{s}" for i, s in groups), "=", str(answer)]:
            raise CheckError(f"{dest.name} / n={n} 的调用记录异常 {line}")
        result.append(dict(n=n, groups=groups, result=answer))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--time", action="store_true", help="另计两个无标记目标的热调用时间")
    args = p.parse_args()
    check_tools()
    (HERE / "runs").mkdir(exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="unroll-", dir=HERE / "runs"))
    print("记录", root, flush=True)
    common = lower(HERE / "arrays/peak.mlir", root)
    library = HERE / "arrays/unroll.mlir"
    for name, width in (("plain", 1), ("four", 4)):
        dest = root / name
        trace = root / (name + "-trace")
        dest.mkdir()
        trace.mkdir()
        flags = [] if width == 1 else [
            f'--transform-preload-library=transform-library-paths="{library}"',
            "--transform-interpreter"]
        text = run(["mlir-opt", common, *flags, "--canonicalize", "--cse"])
        (dest / "loops.mlir").write_text(text)
        (trace / "loops.mlir").write_text(instrument(text, 1 if width == 1 else 2))
        test(dest, False, width)
        rows = test(trace, True, width)
        print(name, "n=11", rows[11])
        if width == 4:
            dump(root / "groups.json", dict(values=VALUES, seed=2, rows=rows))
    print("两版各核对 13 个长度，带标记和无标记的目标均已调用。")
    if args.time:
        from timing import measure
        measure(root, ("plain", "four"), 4097)


if __name__ == "__main__":
    try:
        main()
    except (CheckError, OSError, UnicodeError) as error:
        sys.exit(f"[check] {error}")
