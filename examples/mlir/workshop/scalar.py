"""Labs 3–5: read a registered dialect, link the reader's object and observe calls."""
import argparse
import json
from pathlib import Path
import sys
import tempfile

from check import SOURCES, NEGATIVE
from frontend import HERE, MAX, MIN, Invalid, Unsupported, bind
from native import CheckError, describe, dump, request, run

CHECKED = {p.stem: p for p in sorted((HERE / "checked").glob("*.toy"))}
PROGRAMS = {**CHECKED, **SOURCES, "later": NEGATIVE["later"]}


def roundtrip(opt, ir, folder):
    """Read the submitted form, generic assembly and the registered printer's output."""
    current = folder / "checkpoint.mlir"
    current.write_bytes(ir)
    for name, flags in (("generic", ["--mlir-print-op-generic"]), ("printed", []),
                        ("reread", ["--mlir-print-op-generic"])):
        dest = folder / (name + ".mlir")
        run([opt, current, "--verify-each", *flags, "-o", dest],
            stderr_file=folder / (name + ".log"))
        if not dest.is_file() or not dest.read_bytes().strip():
            raise CheckError(f"{name} 未产生可重读的文件")
        current = dest
    return current.read_bytes()


def observations(program, pairs):
    rows = []
    for flag, x in pairs:
        value, events = program.observe(flag, x)
        if len(events) > 64:
            raise CheckError("源程序超过每次调用 64 条事件的观测上限")
        failed = value == "overflow"
        # Two distinct initial contents also expose an omitted write on success.
        for seed in (-177, 503):
            rows.append(((flag, x, seed), (int(failed), seed if failed else value, *events)))
    return rows


def verify_rows(rows, stdout):
    lines = stdout.splitlines()
    if len(lines) != len(rows):
        raise CheckError(f"应有 {len(rows)} 次调用，收到 {len(lines)} 行")
    for (args, want), line in zip(rows, lines):
        if line != " ".join(map(str, want)):
            raise CheckError(f"(flag, x, 初值)={args}，应得到 (状态, 槽, 事件…)={want}，实得 {line!r}")


def link_and_call(obj, folder, rows):
    # Linux x86-64, little-endian ELF64 ET_REL. Symbols do not prove the C signature.
    if obj[:6] != b"\x7fELF\x02\x01" or obj[16:20] != b"\x01\x00\x3e\x00":
        raise CheckError("需要 Linux x86-64 可重定位目标文件")
    path = folder / "program.o"
    path.write_bytes(obj)
    symbols = run(["nm", "-g", "--defined-only", "-P", path])
    (folder / "symbols.txt").write_text(symbols, encoding="utf-8")
    if not any(line.startswith(("ws_scalar T ", "ws_scalar W ")) for line in symbols.splitlines()):
        raise CheckError("目标没有导出 ws_scalar 函数")
    runtime = HERE.parent / "ir-construction/src/runtime.c"
    run(["cc", "-std=c11", "-no-pie", HERE / "host/checked.c", runtime, path, "-o", folder / "call"])
    inputs = "".join(f"{flag} {x} {seed}\n" for (flag, x, seed), _ in rows)
    (folder / "inputs.txt").write_text(inputs, encoding="utf-8")
    dump(folder / "expected.json", rows)
    stdout = run([folder / "call"], inputs, folder / "call.log")
    (folder / "actual.txt").write_text(stdout, encoding="utf-8")
    verify_rows(rows, stdout)


def deliver(args, folder, program, pairs):
    entry = program.document["entry"]
    tree = folder / "tree.json"
    dump(tree, program.document)
    if args.stage == "dialect":
        ir = request(args.command, "dialect", entry, tree, folder / "dialect", version=2)
        roundtrip(args.opt, ir, folder / "dialect")
        print(f"{folder.name}: IR 已验证并重读。请另查操作注册、诊断和语义。")
        return
    rows = observations(program, pairs)
    if args.object:
        link_and_call(args.object.read_bytes(), folder, rows)
        print(f"{folder.name}: object={len(rows)}")
        return
    modes = ["baseline", "optimized"] if args.stage == "compare" else ["baseline"]
    checkpoints = []
    for mode in modes:
        target = folder / mode
        try:
            obj, ir = request(args.command, "scalar", entry, tree, target, version=2, mode=mode)
            checkpoints.append(roundtrip(args.opt, ir, target))
            link_and_call(obj, target, rows)
        except (CheckError, OSError, UnicodeError) as error:
            raise CheckError(f"{mode} | {error}") from error
    print(folder.name + ": " + " ".join(f"{m}={len(rows)}" for m in modes))
    if len(checkpoints) == 2:
        changed = checkpoints[0] != checkpoints[1]
        print("  重读的 IR 文本" + ("有变化，仍需定位规则和证明" if changed else "相同，未观察到改写"))
        if args.expect_change and not changed:
            raise CheckError("只通过行为检查。指定的正例缺少 IR 变化。")


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_mutually_exclusive_group(required=True)
    for name in ("list", "source", "tree"):
        modes.add_argument("--" + name, action="store_true")
    modes.add_argument("--roundtrip", type=Path, metavar="MODULE")
    modes.add_argument("--object", type=Path, metavar="FILE")
    modes.add_argument("--stage", choices=["dialect", "baseline", "compare"])
    files = p.add_mutually_exclusive_group()
    files.add_argument("--case", choices=PROGRAMS)
    files.add_argument("--input", type=Path, help="自己的 .toy 文件")
    p.add_argument("--opt", help="注册了所需方言的工具，如 ./ws-opt")
    p.add_argument("--at", type=int, nargs=2, action="append", metavar=("FLAG", "X"))
    p.add_argument("--expect-change", action="store_true", help="正例要求两份重读的 IR 文本不同")
    p.add_argument("command", nargs=argparse.REMAINDER)
    a = p.parse_args()
    if a.command[:1] == ["--"]:
        a.command = a.command[1:]
    if bool(a.stage) != bool(a.command):
        p.error("--stage 需要 -- 编译命令，其余入口不接受编译命令")
    if bool(a.stage or a.roundtrip) != bool(a.opt):
        p.error("--stage 和 --roundtrip 需要 --opt，只在这两处指定工具")
    single = a.case or a.input
    if (a.tree or a.object) and not single:
        p.error("--tree 和 --object 需要 --case 或 --input")
    if single and (a.list or a.roundtrip):
        p.error("此入口无需源文件")
    if a.expect_change and (not single or a.stage != "compare"):
        p.error("--expect-change 只用于 --stage compare 的单个正例")
    if a.at and (a.list or a.tree or a.roundtrip or a.stage == "dialect" or
                 any(c not in (0, 1) or not MIN <= x <= MAX for c, x in a.at)):
        p.error("--at 只用于执行。flag 为 0 或 1，x 为有符号 32 位整数")
    return a


def main(args):
    if args.list:
        for name, path in PROGRAMS.items():
            print(name, path.relative_to(HERE.parents[1]))
        return
    if not (args.source or args.tree):
        runs = HERE / "runs"
        runs.mkdir(exist_ok=True)
        root = Path(tempfile.mkdtemp(prefix="scalar-", dir=runs))
        print("记录", root, flush=True)
    if args.roundtrip:
        roundtrip(args.opt, args.roundtrip.read_bytes(), root)
        print("已重读通用格式和注册工具打印的模块")
        return
    cases = PROGRAMS
    if args.input:
        cases = {"custom": args.input}
    elif args.case or args.source:
        key = args.case or "step"
        cases = {key: PROGRAMS[key]}
    for label, path in cases.items():
        program = bind(path.read_text(encoding="utf-8"), path.name, checked=True)
        if args.tree:
            print(json.dumps(program.document, ensure_ascii=False, indent=2))
            return
        if args.source:
            for pair in args.at or [(1, MAX), (0, MAX), (0, MAX - 1)]:
                print(program.document["entry"] + describe(pair, program.observe(*pair)))
            continue
        folder = root / label
        folder.mkdir()
        try:
            deliver(args, folder, program, args.at or program.inputs())
        except (CheckError, OSError, UnicodeError) as error:
            raise CheckError(f"{label} | {error}") from error


if __name__ == "__main__":
    try:
        main(arguments())
    except (Invalid, Unsupported, CheckError, OSError, UnicodeError) as error:
        category = "invalid" if isinstance(error, Invalid) else "unsupported" if isinstance(
            error, Unsupported) else "check"
        sys.exit(f"[{category}] {error}")
