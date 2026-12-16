"""Continue from a checked SSA snapshot or a standalone virtual machine program."""
import argparse
from collections import Counter
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from bridge import ask, load, save
from checker.graph import Graph, fields, require
from checker.ir import Program
from checker.locations import POOL, describe, live_points, verify
from checker.observe import replay
from checker.native import check as native
from checker.verify import ssa

ROOT = Path(__file__).resolve().parent
FILES = {p.stem: p for d in ("units", "machines") for p in sorted((ROOT / d).glob("*.json"))}


def snapshot(path):
    data = load(path.read_text(encoding="utf-8"))
    if path.name.endswith(".ssa.json"):
        # The stage-6 reply alone has no signature, entry, or observations.
        pair = path.with_name(path.name[:-len(".ssa.json")] + ".json")
        src = load(pair.read_text(encoding="utf-8"))
        require(isinstance(src, dict) and "graph" in src and "tests" in src, "missing stage-6 graph")
        graph = Graph(src["graph"])
        ssa(graph, data)
        return {"tests": src["tests"], "ir": {**src["graph"], **data}}
    if isinstance(data, dict) and "source" in data and "params" in data:
        fields(data, ["source", "params", "tests"], "storage input")
        return data
    require(isinstance(data, dict) and "tests" in data and (("ir" in data) != ("machine" in data)),
            "expected tests and either ir or machine")
    return data


def check_goal(goal, before, after):
    def tally(p):
        return Counter(ins[0] for code in p.blocks.values() for ins in code)
    a, b = tally(before), tally(after)
    if goal == "prune":
        require(not b["br"] and not any(after.phis.values()) and not b["set"],
                "prune: remove known branch, redundant join and dead copy")
    elif goal == "reuse":
        require(b["load"] < a["load"], "reuse: no load eliminated")
    elif goal == "hoist":
        def invariant(row):
            return row[0] == "lt" and row[2:] == ["x", 8]
        require(any(invariant(row) for row in after.blocks[after.entry])
                and sum(invariant(row) for code in after.blocks.values() for row in code) == 1,
                "hoist: move x < 8 to the dedicated entry, keep one comparison")
    else:
        require(goal is None, f"unknown exercise goal {goal}")


def check_selection(goal, program, executed, test_count):
    # Only the dedicated pattern exercise constrains the instruction shape.
    kinds = ("lt", "br", "jl")
    static = Counter(row[0] for code in program.blocks.values() for row in code)
    if goal == "fuse":
        require(static["jl"] == 1 and static["lt"] == static["br"] == 0
                and executed["jl"] == test_count,
                "fuse: use a single jl for the comparison and branch, without lt or br")
    else:
        require(goal is None, f"unknown selection exercise {goal}")
    return " ".join(f"{op}={static[op]}" for op in kinds)


def run(opts, label, case, out):
    tests, stage = case["tests"], opts.stage
    machine = case.get("machine")
    obj = case.get("machine", case.get("ir"))
    if obj is None:
        require(stage == "storage" or opts.from_source, "source input needs --stage storage or chain --from-source")
    else:
        p = Program(obj, "machine" in case)
        visits = replay(p, tests, opts.trace)
        print(f"{label}: {'machine' if p.machine else 'SSA'} {len(p.blocks)} blocks, "
              f"{len(tests)} tests, executed {dict(visits)}")
    if stage == "storage" or opts.from_source:
        require(isinstance(case.get("source"), str), "storage needs a view source")
        obj = ask(opts.command, "storage", source=case["source"])
        p = Program(obj)
        require(p.views and obj["params"] == case.get("ir", case)["params"],
                "storage: preserve source parameter names, order and types")
        replay(p, tests, opts.trace)
        save(opts.save, label+".storage.json", {"ir": obj, "tests": tests})
        print(f"  ok {label} storage")
    pool = list(POOL[:2 if opts.registers is None else opts.registers])
    if machine is not None and "home" in case and stage in ("inspect", "emit"):
        pool = case["registers"]
        require(isinstance(pool, list) and pool == list(POOL[:len(pool)]), "invalid saved pool")
    if stage == "inspect":
        if p.machine:
            describe(p)
            if "home" in case:
                verify(p, case["home"], pool)
                print(f"  ok saved locations, {len(pool)} registers available")
        return
    if stage in ("storage", "opt", "select"):
        require(not p.machine, f"{stage} needs SSA")
    if stage in ("alloc", "emit"):
        require(p.machine, f"{stage} needs a machine input")
    if not p.machine:
        ir = obj
        if stage in ("opt", "chain"):
            answer = ask(opts.command, "opt", ir=ir)
            fields(answer, ["blocks", "phis", "idom"], "opt")
            ir = {**ir, "blocks": answer["blocks"], "phis": answer["phis"]}
            rewritten = Program(ir)
            rewritten.check_idom(answer["idom"])
            counts = replay(rewritten, tests, opts.trace)
            check_goal(case.get("goal"), p, rewritten)
            print(f"  ok opt {len(rewritten.blocks)} blocks, executed {dict(counts)}")
            saved = {"ir": ir, "tests": tests, "idom": answer["idom"]}
            if "selection" in case:
                saved["selection"] = case["selection"]
            save(opts.save, label+".opt.json", saved)
        if stage not in ("select", "chain"):
            return
        answer = ask(opts.command, "select", ir=ir)
        fields(answer, ["blocks"], "select")
        machine = {"entry": ir["entry"], "params": ir["params"], "blocks": answer["blocks"]}
        p = Program(machine, True)
        executed = replay(p, tests, opts.trace)
        summary = check_selection(case.get("selection"), p, executed, len(tests))
        print("  ok select, static", summary)
        save(opts.save, label+".machine.json", {"machine": machine, "tests": tests})
        if stage == "select":
            return
    if stage == "emit" and "home" in case:
        home = case["home"]
    elif stage == "emit":
        require(len(pool) == 0, "emit needs a saved allocation or --registers 0 for a stack baseline")
        points, _ = live_points(p)
        home = {v: i for i, v in enumerate(sorted(set().union(*(vs for _, vs in points))))}
    else:
        home = ask(opts.command, "alloc", machine=machine, registers=pool)
    verify(p, home, pool)
    counts = replay(p, tests, home=home)
    slots = max((x + 1 for x in home.values() if type(x) is int), default=0)
    print(f"  ok locations {len(pool)} registers available, frame needs {slots} slots, "
          f"virtual slot reads/writes {counts['slot-read']}/{counts['slot-write']}")
    save(opts.save, label+".alloc.json", {"machine": machine, "tests": tests,
                                        "registers": pool, "home": home})
    if stage == "alloc":
        return
    asm = ask(opts.command, "emit", machine=machine, home=home)
    native(out / (label+".native"), asm, p, tests)
    print(f"  ok native {len(tests)} separately launched host checks")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=("inspect", "storage", "opt", "select", "alloc", "emit", "chain"),
                    default="inspect", help="emit and chain assemble and execute trusted code")
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--case", choices=sorted(FILES))
    group.add_argument("--input", type=Path)
    ap.add_argument("--save", type=Path)
    ap.add_argument("--trace", action="store_true")
    ap.add_argument("--registers", type=int, choices=range(len(POOL)+1))
    ap.add_argument("--from-source", action="store_true", help="start chain with storage lowering")
    ap.add_argument("command", nargs="*")
    opts = ap.parse_args()
    if opts.stage == "inspect":
        if opts.command or opts.save:
            ap.error("inspect takes no command or --save")
    elif not opts.command:
        ap.error("supply your compiler after --")
    if opts.from_source and opts.stage != "chain":
        ap.error("--from-source is for chain")
    if opts.registers is not None and opts.stage not in ("alloc", "emit", "chain"):
        ap.error("--registers is for alloc, emit or chain")
    sources = [opts.input] if opts.input else [FILES[opts.case]] if opts.case else FILES.values()
    explicit = opts.case or opts.input
    with TemporaryDirectory() as tmp:
        for path in sources:
            label = path.stem.removesuffix(".ssa")
            try:
                case = snapshot(path)
                if not explicit:
                    if opts.stage in ("alloc", "emit") and "machine" not in case:
                        continue
                    if opts.stage in ("opt", "select") and "ir" not in case:
                        continue
                    if (opts.stage == "storage" or opts.from_source) and "source" not in case:
                        continue
                if opts.stage == "emit" and "home" in case and opts.registers is not None:
                    ap.error("emit uses the saved allocation's register budget")
                run(opts, label, case, opts.save or Path(tmp))
            except (OSError, subprocess.TimeoutExpired, UnicodeError) as exc:
                print(f"{label}: {exc}", file=sys.stderr)
                return 2
            except (ValueError, RecursionError, KeyError, TypeError) as exc:
                print(f"FAIL {label} {opts.stage}: {exc}", file=sys.stderr)
                return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
