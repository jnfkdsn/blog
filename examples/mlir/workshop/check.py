"""Labs 1–2: compare a compiler's MLIR with the original toycc interpreter."""
import argparse
import json
from pathlib import Path
import sys
import tempfile

from frontend import HERE, TRADITIONAL, MIN, MAX, Invalid, Unsupported, bind
from native import CheckError, build, check_tools, describe, dump, request, run, verify

CASES = HERE / "cases"
SOURCES = {k: TRADITIONAL / "programs" / f"{k}.toy" for k in ("shadow", "update")}
BRANCHES = ("cap", "cold", "near", "logged", "other", "guarded")
SOURCES.update({k: CASES / f"{k}.toy" for k in ("names", "order", *BRANCHES)})
NEGATIVE = {k: CASES / f"{k}.toy" for k in ("illtyped", "later")}


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--list", action="store_true", help="列出源程序与可单练 Pass 的输入")
    mode.add_argument("--source", action="store_true", help="运行源程序")
    mode.add_argument("--tree", action="store_true", help="导出一棵绑定树")
    mode.add_argument("--baseline", action="store_true", help="调用给定的分支 IR")
    mode.add_argument("--stage", choices=("emit", "rewrite", "chain"), help="接入自己的编译器")
    files = p.add_mutually_exclusive_group()
    files.add_argument("--case", choices=[*SOURCES, *NEGATIVE])
    files.add_argument("--input", type=Path, help="自己的 .toy 文件")
    p.add_argument("--ir", type=Path, help="与一个源程序配对的原始 MLIR")
    p.add_argument("--form", choices=["scf", "cf"], help="内置分支输入的控制流形式")
    p.add_argument("--at", type=int, nargs=2, action="append", metavar=("FLAG", "X"),
                   help="只试指定的输入，可重复")
    p.add_argument("command", nargs=argparse.REMAINDER, help="-- 后是编译命令")
    a = p.parse_args()
    if a.command[:1] == ["--"]:
        a.command = a.command[1:]
    if bool(a.stage) != bool(a.command):
        p.error("--stage 与 -- 编译命令配套使用")
    single = a.input or a.case
    if a.tree and not single:
        p.error("--tree 需要 --case 或 --input")
    if a.at and (a.list or a.tree or any(c not in (0, 1) or not MIN <= x <= MAX for c, x in a.at)):
        p.error("--at 只用于执行。flag 为 0 或 1，x 为有符号 32 位整数")
    if a.list and single:
        p.error("--list 列出所有用例，无需指定文件")
    paired = a.baseline or a.stage == "rewrite"
    if a.ir and (not paired or not single or a.form):
        p.error("--ir 用于 baseline 或 rewrite，需指定一个源程序，不能同时用 --form")
    if a.form and not paired:
        p.error("--form 只用于给定的分支 IR")
    if paired and single and a.case not in BRANCHES and not a.ir:
        p.error("该程序没有配套的分支 IR，请另给 --ir 文件")
    return a


def selected(a):
    if a.input:
        return {"custom": a.input}
    if a.case:
        return {a.case: (SOURCES | NEGATIVE)[a.case]}
    if a.source:
        return {k: SOURCES[k] for k in ("shadow", "update")}
    if a.baseline or a.stage == "rewrite":
        return {k: SOURCES[k] for k in BRANCHES}
    return SOURCES


def check_case(a, folder, label, program, inputs, expected):
    folder.mkdir()
    entry = program.document["entry"]
    binding = folder / "tree.json"
    dump(binding, program.document)
    dump(folder / "expected.json", [{"input": pair, "value": value, "calls": events}
                                    for pair, (value, events) in zip(inputs, expected)])
    step = "emit" if a.stage in ("emit", "chain") else "baseline"
    try:
        if step == "emit":
            ir = request(a.command, "emit", entry, binding, folder / "emit")
        else:
            source = a.ir or CASES / f"{label}.mlir"
            if a.form == "cf":
                ir = run(["mlir-opt", source, "--convert-scf-to-cf"]).encode()
            else:
                ir = source.read_bytes()
        before = folder / "before"
        original = build(before, ir)
        verify(before, inputs, expected)
        summary = f"{label}: before={len(inputs)}"
        if a.stage in ("rewrite", "chain"):
            step = "rewrite"
            # Always pass the verified module, including in a composed run.
            result = request(a.command, step, entry, before / "program.mlir", folder / step)
            after = folder / "after"
            changed = build(after, result) != original
            verify(after, inputs, expected)
            summary += f" after={len(inputs)} IR={'changed' if changed else 'same'}"
            if a.stage == "rewrite" and label == "cap" and not a.ir and not changed:
                raise CheckError(f"{summary}\n只通过行为对照。cap 的分支输入未产生可观察的 IR 变化。")
        print(summary)
    except (CheckError, OSError, UnicodeError) as error:
        raise CheckError(f"{label} / {step} | {error}") from error


def main(a):
    if a.list:
        for key, path in (SOURCES | NEGATIVE).items():
            kind = "diagnostic" if key in NEGATIVE else "emit"
            print(f"{key:9} {kind:10} {'rewrite' if key in BRANCHES else '':7} {path.name}")
        return
    root = None
    for label, path in selected(a).items():
        program = bind(path.read_text(encoding="utf-8"), path.name)
        if a.tree:
            print(json.dumps(program.document, ensure_ascii=False, indent=2))
            return
        pairs = a.at or ([(1, 10), (0, 10)] if a.source else program.inputs())
        expected = [program.observe(*pair) for pair in pairs]
        if a.source:
            for pair, result in zip(pairs, expected):
                print(program.document["entry"] + describe(pair, result))
            continue
        if any(len(events) > 64 for _, events in expected):
            raise CheckError("源程序超过宿主每次调用 64 条事件的观测上限")
        if root is None:
            check_tools()
            runs = HERE / "runs"
            runs.mkdir(exist_ok=True)
            root = Path(tempfile.mkdtemp(prefix=(a.stage or "baseline") + "-", dir=runs))
            print("记录", root, flush=True)
        check_case(a, root / label, label, program, pairs, expected)
    if a.stage in ("rewrite", "chain"):
        print("请对读 before 与 after，确认变化来自自己的规则，并说明保留行为的条件。")


if __name__ == "__main__":
    try:
        main(arguments())
    except (Invalid, Unsupported, CheckError, OSError, UnicodeError) as error:
        category = "invalid" if isinstance(error, Invalid) else "unsupported" if isinstance(
            error, Unsupported) else "check"
        sys.exit(f"[{category}] {error}")
