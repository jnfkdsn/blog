"""Lab 9: compare two CPU implementations and observe the groups they actually run."""
import argparse
from pathlib import Path
import sys

import array_host
from arrays import CASES, POSITIVE, new_folder
from frontend import ARRAY, Invalid, Unsupported, bind
from native import CheckError, dump, request, run
from scalar import roundtrip
from views import crossings, reference, trial, trials


def long_sizes(width, blocks):
    end = width * blocks
    return end - 1, end, end + 1


def boundary_suite(width, blocks):
    if not 2 <= width <= 256 or not 2 <= blocks <= 128:
        raise CheckError("请选 2–256 的分组宽度和 2–128 个完整组")
    edges = long_sizes(width, blocks)
    suite = crossings(edges[-1])
    for size in sorted({0, 1, width - 1, width, width + 1, 2 * width - 1, *edges}):
        wide = crossings(size)[0]
        if size in edges[:-1]:
            # Same starting offsets and input prefix as wide (the third length).
            suite.append(dict(wide, name=f"n{size}-wide"))
        original = wide["blocks"]
        for start in (0, 1):
            # Only move the windows. Keep logical input, output and both capacities.
            src = original[0][1:] + [911]
            dst = original[1][2:] + [912, 913]
            if start:
                src = src[-1:] + src[:-1]
                dst = dst[-1:] + dst[:-1]
            suite.append(trial(f"n{size}-offset{start}", [src, dst],
                               [0, start, size], [1, start, size + 1], size))
    return suite + list(trials().values())


def verify_groups(suite, rows, width):
    limits = {t["name"]: max(0, t["n"]) for t in suite}
    for row in rows:
        label = row["name"]
        chunks = row["chunks"]
        if row["path"] == 1:
            if chunks:
                raise CheckError(f"{label} 顺序路径却有分组记录")
            continue
        if row["status"]:
            raise CheckError(f"{label} 本项张量路径只接收能正常完成的调用")
        n = limits[label]
        end = 0
        full = 0
        for start, size in sorted(chunks):
            if start != end or not 1 <= size <= width or start + size > n:
                raise CheckError(f"{label} 应从位置 {end} 继续覆盖，收到 ({start}, {size})，n={n}")
            end += size
            full += size == width
        if end != n:
            raise CheckError(f"{label} 已覆盖 {end} 个元素，实际需要 {n} 个")
        if label in {"wide", "longer", "changed"} and not full:
            raise CheckError(f"{label} 没有观察到完整的 {width} 元素组")


def boundary_report(suite, trace, grouped, width, blocks, dest):
    """Report what actually ran. A permitted fallback does not test a group."""
    sizes = long_sizes(width, blocks)
    by_name = {t["name"]: t for t in suite}
    counts = {n: [0, 0, 0] for n in sizes}
    with dest.open("w", encoding="utf-8") as out:
        print("n\tname\tseed\ttrace\tscheduled-trace\tfull_groups", file=out)
        for before, after in zip(trace, grouped, strict=True):
            name = after["name"]
            n = by_name[name]["n"]
            # Only the three paired layouts. Old trials can have the same n.
            if n not in counts or not (name == "wide" or name.startswith(f"n{n}-")):
                continue
            full = sum(size == width for _, size in after["chunks"])
            print(n, name, after["seed"], before["path"], after["path"], full,
                  sep="\t", file=out)
            if after["path"] == 1:
                counts[n][0] += 1
            elif not full:
                counts[n][1] += 1
            else:
                counts[n][2] += 1
    return counts


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument("--list", action="store_true")
    action.add_argument("--compare", action="store_true")
    p.add_argument("--width", type=int, required=True)
    p.add_argument("--blocks", type=int, default=32)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--case", choices=sorted(POSITIVE))
    source.add_argument("--input", type=Path)
    p.add_argument("--time", action="store_true")
    p.add_argument("--require-boundaries", action="store_true",
                   help="要求三个长边界各有至少一次调度诊断调用执行完整组")
    p.add_argument("--opt")
    p.add_argument("command", nargs=argparse.REMAINDER)
    a = p.parse_args()
    if a.command[:1] == ["--"]:
        a.command = a.command[1:]
    if a.list and (a.opt or a.command or a.time or a.case or a.input or a.require_boundaries):
        p.error("--list 只需要 --width 和可选的 --blocks")
    if a.compare and not (a.opt and a.command):
        p.error("--compare 需要 --opt 和 -- 编译命令")
    if a.time and a.input:
        p.error("热调用计时只用于两份内置正例")
    return a


def main(a):
    suite = boundary_suite(a.width, a.blocks)
    if a.list:
        for t in suite:
            print(t["name"], t["n"], t["a"], t["b"], "×", t["repeat"])
        return
    path = a.input or CASES[a.case or "sweep"]
    program = bind(path.read_text(encoding="utf-8"), path.name, views=True)
    entry = program.document["entry"]
    fn = next(f for f in program.document["functions"] if f["name"] == entry)
    if tuple(p["type"] for p in fn["params"]) != ARRAY.params:
        raise CheckError("调度对照需要双视图程序")
    rows = reference(program, suite)
    root = new_folder()
    binding = root / "tree.json"
    dump(binding, program.document)
    dump(root / "calls.json", suite)
    checkpoints = {}
    for mode in ("dispatch", "scheduled", "trace", "scheduled-trace"):
        scheduled = mode.startswith("scheduled")
        trace = mode.endswith("trace")
        grouped = scheduled and trace
        folder = root / mode
        try:
            obj, ir = request(a.command, "arrays", entry, binding, folder, version=3,
                              mode=mode, width=a.width if scheduled else None)
            checkpoints[mode] = roundtrip(a.opt, ir, folder)
            actual = array_host.observe(obj, folder, suite, rows, traced=trace,
                                        require_paths=trace, grouped=grouped)
            if mode == "trace":
                original_trace = actual
            if grouped:
                verify_groups(suite, actual, a.width)
                counts = boundary_report(suite, original_trace, actual, a.width,
                                         a.blocks, root / "boundaries.tsv")
            if not trace:
                code = run(["objdump", "-dr", folder / "program.o"])
                (folder / "disassembly.txt").write_text(code, encoding="utf-8")
        except CheckError as error:
            raise CheckError(f"{mode} | {error}") from error
    if checkpoints["dispatch"] == checkpoints["scheduled"]:
        raise CheckError("两份无标记检查点重读后相同。请交出调度后仍能区分两版的检查点")
    missing = []
    for n, (fallback, partial, whole) in counts.items():
        print(f"  n={n} 调度诊断调用次数：顺序 {fallback}，张量但无整组 {partial}，含整组 {whole}")
        if not whole:
            missing.append(n)
    if missing:
        detail = f"长度 {missing} 未观察到完整组，见 boundaries.tsv"
        if a.require_boundaries:
            raise CheckError(detail)
        print("  覆盖提示", detail)
    print("行为、指定分派和已报告的分组通过核对。请对照两版检查点和无标记目标中的实际循环。")
    if a.time:
        from timing import measure
        measure(root, ("dispatch", "scheduled"), suite[0]["n"], program)


if __name__ == "__main__":
    try:
        main(arguments())
    except (Invalid, Unsupported, CheckError, OSError, UnicodeError) as error:
        sys.exit(f"[check] {error}")
