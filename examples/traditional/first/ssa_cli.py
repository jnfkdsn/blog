"""Print SSA for a .toy program or compare the tree, ordinary CFG and both SSA versions."""
import argparse
from copy import deepcopy
from pathlib import Path
import construct
import frontend
import optimizer
import sealed
from ssa_ir import dump, read_module, run


def compare(bodies, module, versions, name, inputs, cells):
    graphs = {k: f.graph for k, f in module.items()}
    result, events, memory = frontend.compare(bodies, graphs, name, inputs, cells)
    expected = (type(result), result, events, memory)
    print("tree = cfg", result, "calls", events, "memory", memory)
    for method, program in versions.items():
        args, other = deepcopy((inputs, cells))
        value, log, route = run(program, name, *args)
        if (type(value), value, log, other) != expected:
            raise AssertionError((method, name, value, log, other, expected))
        print(method, value, "calls", log, "memory", other, "path", "->".join(route))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("path", type=Path)
    ap.add_argument("--entry", help="function to print or run")
    ap.add_argument("--run", nargs="*", metavar="ARG", help="compare one call instead of printing IR")
    ap.add_argument("--memory", help="comma-separated i32 cells, each view argument is start:length")
    ap.add_argument("--method", choices=["idf", "sealed"], help="print only this SSA form")
    ap.add_argument("--opt", action="store_true", help="also run the verified SSA optimizer")
    ap.add_argument("--trace", action="store_true", help="with --opt, print or execute snapshots after each pass")
    args = ap.parse_args()
    if args.trace and not args.opt:
        ap.error("--trace 需要 --opt")
    try:
        bodies, module = read_module(args.path.read_text(encoding="utf8"))
        if not module or args.entry is not None and args.entry not in module:
            ap.error("请选择源文件中定义的函数")
        if args.run is not None:
            if args.method:
                ap.error("--run 总会比较两种算法，--method 仅用于打印")
            if not args.entry and len(module) > 1:
                ap.error("请用 --entry 选出要运行的函数")
            name = args.entry or next(iter(module))
            params = module[name].params
            if len(args.run) != len(params):
                ap.error(f"{name} 需要 {len(params)} 个参数")
            cells = None
            if args.memory is not None:
                cells = [frontend.integer(x) for x in args.memory.split(",")] if args.memory else []
            inputs = [frontend.argument(t, x, cells) for t, x in zip(params.values(), args.run)]
        elif args.memory is not None:
            ap.error("--memory 需要与 --run 一起使用")
    except (OSError, ValueError) as error:
        ap.error(str(error))
    versions = {}
    for method, make in [("idf", construct.construct), ("sealed", sealed.construct)]:
        if not args.method or args.method == method:
            versions[method] = {k: make(f) for k, f in module.items()}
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
        compare(bodies, module, versions, name, inputs, cells)
        return
    for method, program in versions.items():
        for name, ir in program.items():
            if not args.entry or name == args.entry:
                print(name, method, module[name].params, "->", module[name].result)
                dump(ir)


if __name__ == "__main__":
    main()
