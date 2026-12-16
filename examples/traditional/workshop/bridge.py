"""Carry a real ordinary CFG from a source compiler or a file into flow and SSA."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from checker.graph import Graph, replay, require
from checker import verify


SAMPLES = {p.stem: p for p in sorted(Path(__file__).with_name("graphs").glob("*.json"))}


def unique(pairs):
    obj = {}
    for key, val in pairs:
        require(key not in obj, f"duplicate JSON key {key!r}")
        obj[key] = val
    return obj


def load(text):
    return json.loads(text, object_pairs_hook=unique)


def ask(command, stage, **inputs):
    request = json.dumps({"stage": stage, **inputs}) + "\n"
    proc = subprocess.run(command, input=request, capture_output=True, timeout=10,
                          text=True, encoding="utf-8")
    require(proc.returncode == 0, f"{stage}: exit {proc.returncode}: {proc.stderr.strip()[:800]}")
    try:
        return load(proc.stdout)
    except ValueError as exc:
        raise ValueError(f"{stage}: expected one JSON reply ({exc}), got {proc.stdout[:180]!r}") from exc


def save(folder, filename, obj):
    if folder:
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / filename
        with path.open("x", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, ensure_ascii=False)
            f.write("\n")
        print(f"  saved {path}")


def run(args, label, sample):
    require(isinstance(sample, dict) and "tests" in sample, "case needs tests")
    source, tests = sample.get("source"), sample["tests"]
    stage = args.stage
    export = stage in ("cfg", "chain")
    if export:
        require(isinstance(source, str) and source.strip(), "cfg needs a source program")
        raw = ask(args.command, "cfg", source=source)
    else:
        require("graph" in sample, "supply a graph or select --stage cfg")
        raw = sample["graph"]
    g = Graph(raw)
    paths = replay(g, tests, trace=args.trace)
    if sample.get("repeat"):
        require(any(len(set(p)) < len(p) for p in paths), "no test traversed a loop backedge")
    info = f"{len(g.code)}/{len(raw['blocks'])} reachable, {len(tests)} runs"
    if stage == "inspect":
        print(f"{label}: {info}  {'source + graph' if source else 'graph'}")
        return
    if export:
        save(args.save, label + ".json", {**sample, "graph": raw})
        print(f"ok {label} cfg  {info}")
    if stage == "chain":
        for test in tests:
            answer = ask(args.command, "run", source=source, args=test["args"])
            obs = {k: test[k] for k in ("result", "calls")}
            expected = {"tree": obs, "cfg": obs}
            require(json.dumps(answer, sort_keys=True) == json.dumps(expected, sort_keys=True),
                    f"run {test['args']}: expected {expected}, got {answer}")
        print(f"ok {label} run  tree + cfg")
    if stage in ("flow", "chain"):
        facts = ask(args.command, "flow", graph=raw)
        verify.flow(g, facts, args.part)
        save(args.save, label + ".flow.json", facts)
        print(f"ok {label} flow  {args.part or 'all'}")
    if stage in ("ssa", "chain"):
        ssa = ask(args.command, "ssa", graph=raw)
        verify.ssa(g, ssa)
        replay(g, tests, ssa, trace=args.trace)
        save(args.save, label + ".ssa.json", ssa)
        print(f"ok {label} ssa  {sum(map(len, ssa['phis'].values()))} phi, {len(tests)} runs")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=("inspect", "cfg", "flow", "ssa", "chain"), default="inspect",
                    help="inspect fixtures (default), export cfg, check flow or ssa, or chain from source")
    select = ap.add_mutually_exclusive_group()
    select.add_argument("--case", choices=list(SAMPLES))
    select.add_argument("--input", type=Path, help="a case file including tests")
    ap.add_argument("--part", choices=("reach", "live", "dom"), help="check only this part of flow")
    ap.add_argument("--trace", action="store_true", help="show block visits and observations")
    ap.add_argument("--save", type=Path, help="save checked outputs in a fresh directory")
    ap.add_argument("command", nargs="*", help="after --, the learner's compiler command")
    args = ap.parse_args()
    if args.part and args.stage != "flow":
        ap.error("--part requires --stage flow")
    if args.stage == "inspect":
        if args.command or args.save:
            ap.error("inspect takes neither a command nor --save; select --stage cfg, flow, ssa or chain")
    elif not args.command:
        ap.error("supply a compiler command after --")
    if args.input:
        sources = {args.input.stem: args.input}
    elif args.case:
        sources = {args.case: SAMPLES[args.case]}
    else:
        sources = SAMPLES
    for label, path in sources.items():
        try:
            sample = load(path.read_text(encoding="utf-8"))
            if not (args.case or args.input) and args.stage in ("cfg", "chain") and "source" not in sample:
                continue
            run(args, label, sample)
        except (OSError, subprocess.TimeoutExpired, UnicodeError) as exc:
            print(f"{label}: {exc}", file=sys.stderr)
            return 2
        except (ValueError, RecursionError) as exc:
            print(f"FAIL {label} {args.stage}: {exc}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
