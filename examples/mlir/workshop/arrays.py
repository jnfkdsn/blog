"""Labs 6–8: observe a loop, inspect a candidate, call one binary on changing views."""
import argparse
import json
from pathlib import Path
import sys
import tempfile

import array_host
from frontend import HERE, MAX, MIN, Invalid, Unsupported, bind
from native import CheckError, describe, dump, request, run
import scalar
from views import crossings, reference, source_limit, trials, walk


CASES = {p.stem: p for p in sorted((HERE / "arrays").glob("*.toy"))}
POSITIVE = {"sweep", "renamed"}


def arguments(changes=None):
    p = argparse.ArgumentParser(description=__doc__ if changes is None else "实验 10 · 新需求与旧接口")
    action = p.add_mutually_exclusive_group(required=True)
    for name in ("list", "source", "tree"):
        action.add_argument("--" + name, action="store_true")
    if changes is None:
        action.add_argument("--walk", action="store_true")
    else:
        p.set_defaults(walk=False)
    action.add_argument("--object", type=Path)
    stages = ["baseline", "compare"]
    if changes is None:
        stages.append("recognize")
    action.add_argument("--stage", choices=stages)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--input", type=Path)
    source.add_argument("--case", choices=CASES if changes is None else changes)
    data = p.add_mutually_exclusive_group()
    data.add_argument("--trial", choices=trials(), action="append")
    data.add_argument("--calls", type=Path, help="一个或多个自备调用组成的 JSON 数组")
    data.add_argument("--at", nargs=2, action="append", type=int, metavar=("FLAG", "X"))
    p.add_argument("--opt", help="读写中间程序的注册工具")
    p.add_argument("--trace", action="store_true", help="--object 为带有路径标记的目标")
    p.add_argument("--require-paths", action="store_true", help="在自己的正例上检查两种长度及回退")
    p.add_argument("--length", type=int, help="第一组长输入的 n，默认 257")
    p.add_argument("command", nargs=argparse.REMAINDER)
    a = p.parse_args()
    if a.command[:1] == ["--"]:
        a.command = a.command[1:]
    if bool(a.stage) != bool(a.opt) or bool(a.stage) != bool(a.command):
        p.error("只有 --stage 需要 --opt 和 -- 编译命令，两项缺一不可")
    if a.trace and not a.object:
        p.error("--trace 与 --object 一起使用")
    if a.list or a.walk:
        if a.input or a.case:
            p.error("此命令无需指定程序")
    if not (a.source or a.object or a.stage in ("baseline", "compare")) and (a.trial or a.calls or a.at):
        p.error("此命令不接受运行时实参")
    if a.at and any(flag not in (0, 1) or not MIN <= x <= MAX for flag, x in a.at):
        p.error("flag 应为 0/1，x 应为 i32")
    if a.length is not None and not 2 <= a.length <= 65536:
        p.error("--length 在 2 到 65536 之间")
    if (a.require_paths or a.length is not None) and (
            not (a.stage == "compare" or a.trace) or a.calls or a.trial or a.at):
        p.error("路径验收使用 --stage compare 或 --object 文件 --trace 的完整调用组")
    return a


def new_folder():
    runs = HERE / "runs"
    runs.mkdir(exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="views-", dir=runs))
    print("记录", root, flush=True)
    return root


def scalar_loop(a, program):
    evolved = program.document["version"] == 4
    if a.calls or a.trial or a.trace or a.require_paths or a.length:
        raise CheckError("标量入口使用 --at，不接受数组选项")
    if not evolved and a.stage in ("recognize", "compare"):
        raise CheckError("标量回边使用 --source、--stage baseline 或 --object，可指定 --at")
    a.expect_change = False
    pairs = a.at or (program.inputs() if evolved else [(0, 7), (1, 7), (1, MAX - 1)])
    with source_limit():
        if a.source:
            for pair in pairs:
                print(program.document["entry"] + describe(pair, scalar.observe_one(program, *pair)))
            return
        rows = scalar.observations(program, pairs)
    scalar.deliver(a, new_folder(), program, pairs, rows=rows)


def recognize(a, program, folder, binding, positive):
    target = folder / "recognize"
    ir, decision, reason = request(a.command, "recognize", program.document["entry"],
                                   binding, target, version=3)
    scalar.roundtrip(a.opt, ir, target)
    print(decision, reason)
    if decision == "ordered":
        if positive:
            raise CheckError("指定的正例尚未交付候选")
        return
    # An independent, standard boundary. Tool acceptance alone cannot establish the mapping.
    source = target / "checkpoint.mlir"
    run([a.opt, source, "--ws-inspect-1d", "-o", "/dev/null"],
        stderr_file=target / "uses.txt")
    run(["mlir-opt", source, "--verify-each", "--one-shot-bufferize=bufferize-function-boundaries",
         "-o", target / "buffers.mlir"], stderr_file=target / "buffers.log")
    print("已运行 One-Shot Bufferize。请对照实际迭代域、索引和缓冲化结果。")


def select(a, positive):
    cases = trials()
    if a.calls:
        data = json.loads(a.calls.read_text(encoding="utf-8"))
        if not isinstance(data, list) or not data:
            raise CheckError("--calls 需要非空 JSON 数组")
        return data, False
    if a.trial:
        return [cases[key] for key in a.trial], False
    if a.source:
        return [cases["forward"]], False
    require = (positive or a.require_paths) and (a.stage == "compare" or a.trace)
    if a.length and not require:
        raise CheckError("自备正例请同时指定 --require-paths")
    if require:
        long_calls = crossings(a.length or 257, check_pair=positive and a.case == "pair")
        return long_calls + list(cases.values()), True
    return list(cases.values()), False


def main(a, changes=None):
    cases = CASES if changes is None else changes
    if a.list:
        print("源文件", " ".join(cases))
        print("调用组", " ".join(trials()))
        return
    name = a.case or ("sweep" if changes is None else "gate")
    path = a.input or cases[name]
    program = bind(path.read_text(encoding="utf-8"), path.name, views=True, changes=changes is not None)
    if a.tree:
        print(json.dumps(program.document, indent=2, ensure_ascii=False))
        return
    if a.walk:
        print(json.dumps(walk(program), indent=2))
        return
    entry = program.document["entry"]
    fn = next(f for f in program.document["functions"] if f["name"] == entry)
    if fn["params"][0]["type"] == "bool":
        scalar_loop(a, program)
        return
    if a.at:
        raise CheckError("双视图程序请用 --trial 或 --calls")
    positive = a.input is None and name in (POSITIVE if changes is None else {"pair"})
    if a.stage == "recognize":
        folder = new_folder()
        dump(folder / "tree.json", program.document)
        recognize(a, program, folder, folder / "tree.json", positive)
        return
    suite, require = select(a, positive)
    if a.source:
        for row in reference(program, suite, seeds=(-177,)):
            print(json.dumps(row, ensure_ascii=False))
        return
    expected = reference(program, suite)
    folder = new_folder()
    dump(folder / "calls.json", suite)
    if a.object:
        array_host.observe(a.object.read_bytes(), folder, suite, expected,
                           traced=a.trace, require_paths=require)
        return
    binding = folder / "tree.json"
    dump(binding, program.document)
    modes = ["baseline", "dispatch", "trace"] if a.stage == "compare" else ["baseline"]
    for mode in modes:
        dest = folder / mode
        try:
            obj, ir = request(a.command, "arrays", entry, binding, dest,
                              version=program.document["version"], mode=mode)
            scalar.roundtrip(a.opt, ir, dest)
            array_host.observe(obj, dest, suite, expected, traced=mode == "trace",
                               require_paths=require and mode == "trace")
        except (CheckError, OSError, UnicodeError) as error:
            raise CheckError(f"{mode} | {error}") from error
    if a.stage == "compare":
        if require:
            print("已观察诊断目标的路径切换，请对照入口标记位置和无标记版本。")
        else:
            print("本组只对照行为与单次标记，未验收路径切换。")


def cli(changes=None):
    try:
        main(arguments(changes), changes)
    except (Invalid, Unsupported, CheckError, OSError, UnicodeError, json.JSONDecodeError) as error:
        category = "invalid" if isinstance(error, Invalid) else "unsupported" if isinstance(
            error, Unsupported) else "check"
        sys.exit(f"[{category}] {error}")


if __name__ == "__main__":
    cli()
