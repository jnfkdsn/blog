"""Inspect a Toy source file, compare executions or emit x86-64 assembly."""
import argparse
from copy import deepcopy
from pathlib import Path

from toycc import driver, interpreter
from toycc.frontend import tree
from toycc.frontend.source import Source
from toycc.frontend.syntax import Parser, Diagnostic
from toycc.ir.ssa_ir import dump, run
from toycc.transforms import optimizer


def compare(bodies, module, versions, name, inputs, cells):
    graphs = {k: f.graph for k, f in module.items()}
    result, events, memory = interpreter.compare(bodies, graphs, name, inputs, cells)
    expected = (type(result), result, events, memory)
    print("tree = cfg", result, "calls", events, "memory", memory)
    for method, program in versions.items():
        args, other = deepcopy((inputs, cells))
        value, log, route = run(program, name, *args)
        if (type(value), value, log, other) != expected:
            raise AssertionError((method, name, value, log, other, expected))
        print(method, value, "calls", log, "memory", other, "path", "->".join(route))


def show_ssa(args, bodies, module, calls):
    versions = {}
    for method in ("idf", "sealed"):
        if not args.method or args.method == method:
            versions[method] = driver.build_ssa(module, method)
            if args.opt:
                snapshots = [] if args.trace else None
                optimized, report = optimizer.optimize(module, versions[method], trace=snapshots)
                if not report.converged:
                    print(method, "optimization budget reached", report.rounds)
                if args.trace:
                    for r, step, snapshot in snapshots:
                        versions[f"{method}.{r}.{step}"] = snapshot
                versions[method + ".opt"] = optimized
    if args.run is not None:
        name, inputs, cells = calls[0]
        compare(bodies, module, versions, name, inputs, cells)
        return
    for method, program in versions.items():
        for name, ir in program.items():
            if not args.entry or name == args.entry:
                print(name, method, module[name].params, "->", module[name].result)
                dump(ir)


def parse_args(argv):
    ap = argparse.ArgumentParser(prog="python3 -m toycc", description=__doc__)
    ap.add_argument("path", type=Path, help="UTF-8 .toy source")
    modes = ap.add_mutually_exclusive_group()
    modes.add_argument("--emit", choices=("tokens", "ast", "bound", "cfg", "ssa", "asm"),
                       default="bound", help="stop at this representation (default: bound tree)")
    for stage in ("tokens", "ast", "cfg"):
        modes.add_argument("--" + stage, dest="emit", action="store_const", const=stage,
                           help="shortcut for --emit " + stage)
    ap.add_argument("--run", nargs="*", metavar="ARG", help="compare tree and CFG, plus SSA with --emit ssa")
    ap.add_argument("--entry", help="function to inspect in CFG/SSA or to execute")
    ap.add_argument("--memory", help="comma-separated cells, views use start:length")
    ap.add_argument("--method", choices=("idf", "sealed"), help="print one SSA form or select assembly input")
    ap.add_argument("--opt", action="store_true", help="optimize SSA before emission")
    ap.add_argument("--trace", action="store_true", help="also show each optimization step in SSA")
    ap.add_argument("--alloc", choices=("stack", "scan", "color"))
    ap.add_argument("--regs", type=int, choices=range(7))
    ap.add_argument("--no-schedule", action="store_true")
    ap.add_argument("--report", type=Path, help="write register intervals and frame layout")
    ap.add_argument("-o", type=Path, help="assembly file (default: stdout)")
    args = ap.parse_args(argv)
    if args.emit != "asm" and (args.o or args.report or args.alloc or args.regs is not None or args.no_schedule):
        ap.error("后端参数需要 --emit asm")
    if args.emit not in ("ssa", "asm") and (args.opt or args.method):
        ap.error("--opt 和 --method 仅用于 SSA 或汇编")
    if args.trace and not (args.opt and args.emit == "ssa"):
        ap.error("--trace 需要 --emit ssa --opt")
    if args.run is None:
        if args.memory is not None:
            ap.error("--memory 需要与 --run 一起使用")
        if args.entry is not None and args.emit not in ("cfg", "ssa"):
            ap.error("--entry 需要指定执行或查看 CFG、SSA")
    elif args.emit not in ("bound", "cfg", "ssa") or args.method:
        ap.error("--run 对照树和图，指定 --emit ssa 时总会比较两种构造")
    outputs = [p.resolve() for p in (args.o, args.report) if p]
    if args.path.resolve() in outputs or len(set(outputs)) != len(outputs):
        ap.error("源文件、汇编和分配记录需要不同的路径")
    return ap, args


def arguments(args, module, entries):
    if args.run is None:
        return []
    if args.emit == "ssa" and len(entries) != 1:
        raise ValueError("请用 --entry 选出要运行的函数")
    cells = None
    if args.memory is not None:
        cells = [interpreter.integer(s) for s in args.memory.split(",")] if args.memory else []
    calls = []
    for name in entries:
        params = module[name].params
        if len(args.run) != len(params):
            raise ValueError(f"{name} 需要 {len(params)} 个参数，可用 --entry 选择单一入口")
        values = [interpreter.argument(t, v, cells) for t, v in zip(params.values(), args.run)]
        calls.append((name, values, cells))
    return calls


def main(argv=None):
    ap, args = parse_args(argv)
    try:
        text = args.path.read_bytes().decode("utf-8")
    except (UnicodeError, OSError) as e:
        ap.error(str(e))
    source = Source(text)
    parser = Parser(text)
    if args.emit == "tokens":
        for t in parser.tokens:
            print(t)
        return int(any(t.kind == "bad" for t in parser.tokens))
    module = parser.file()
    if args.emit == "ast":
        print(module.show())
    if parser.errors:
        for d in parser.errors:
            print(source.diagnostic(d))
        return 1
    if args.emit == "ast":
        return 0
    try:
        functions = source.bind(module)
    except tree.BindingError as e:
        print(source.diagnostic(Diagnostic(*e.span, e.message)))
        return 1
    if args.run is None and args.emit == "bound":
        for name, code in functions.items():
            print(name, code)
        return 0
    entries = [args.entry] if args.entry is not None else list(functions)
    if not entries or entries[0] not in functions:
        ap.error("请选择源文件中定义的函数")
    module = driver.lower_module(functions, source.signatures)
    if args.emit == "asm":
        report = []
        code = driver.assembly(module, method=args.method or "idf", opt=args.opt,
                               mode=args.alloc or "scan", registers=2 if args.regs is None else args.regs,
                               report=report if args.report else None, reorder=not args.no_schedule)
        if args.o:
            args.o.write_text(code, encoding="utf8")
        else:
            print(code, end="")
        if args.report:
            args.report.write_text("".join(report), encoding="utf8")
        return 0
    try:
        calls = arguments(args, module, entries)
    except ValueError as error:
        ap.error(str(error))
    if args.emit == "ssa":
        show_ssa(args, functions, module, calls)
        return 0
    graphs = {name: fn.graph for name, fn in module.items()}
    if args.run is None:
        for name in entries:
            print(name)
            for label, block in graphs[name].items():
                print(label + ":")
                for inst in block:
                    print("  ", *inst)
        return 0
    for name, values, cells in calls:
        result, events, memory = interpreter.compare(functions, graphs, name, values, cells)
        final = "" if memory is None else f"  memory={memory}"
        print(f"{name}({', '.join(args.run)})  result={result}  calls={events}{final}")
    return 0
