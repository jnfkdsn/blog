"""Run from the semantics directory. The two fragments of ch. 8 use separate evaluators."""
import argparse
import json
from itertools import product
from pathlib import Path

from core.counters import (
    Plain, Split, audit, direct, finished, observe_split, plain_step, split_step, violations,
)
from core.effects import emit, seq
from core.factories import VARIANTS, run, snapshots
from core.frames import execute
from core.inference import bind
from core.observations import PICK, aliases, behaviors, compare, movements, twice_called
from core.terms import LOOP, add, var


def project(run):
    """Observe the whole closed term. No external storage is inspected here."""
    return run.status, run.value, tuple(run.events)


def contexts():
    for write in (False, True):
        for shared in (False, True):
            r = execute(aliases(shared, write=write))
            print("write" if write else "read only", "shared" if shared else "copy",
                  project(r), "private cells", len(r.store))


def motion():
    for name, (source, target) in movements():
        print(name, *(project(execute(term)) for term in (source, target)))


def calls():
    for alias in (False, True):
        terms = twice_called(alias=alias)
        print("same p" if alias else "fresh q", *(project(execute(e)) for e in terms))


def show_set(values):
    return "{" + ", ".join(sorted(map(str, values))) + "}"


def choices():
    x = var("x")
    once = bind("x", PICK, add(x, x))
    twice = add(PICK, PICK)
    for name, term in [("twice", twice), ("once", once), ("may loop", ("either", 0, LOOP)),
                       ("prefix", seq(emit(3), LOOP)), ("lost", seq(LOOP, emit(3)))]:
        print(name, show_set(behaviors(term)))
    print("twice -> once, new behaviors", show_set(compare(twice, once)))
    print("once -> twice, new behaviors", show_set(compare(once, twice)))


def records():
    runs = {fault or "normal": audit(10, (3, 2, "read"), fault)
            for fault in (None, "stale", "spin")}
    return json.dumps(runs, ensure_ascii=False, indent=2) + "\n"


def factory_records():
    cases = {calls: {"apart": snapshots(calls), "alias": snapshots(calls, True)}
             for calls in ("fffgf", "ffffg")}
    return json.dumps(cases, ensure_ascii=False, separators=(",", ":")) + "\n"


def handles(calls, alias):
    print("g = f" if alias else "g = make 0", "calls", calls)
    for variant in VARIANTS:
        replies, cells = run(variant, calls, alias)
        print(variant, "replies", replies, "cells", cells)


def counters(commands, initial, fault):
    rows, status = audit(initial, commands, fault)
    for i, r in enumerate(rows):
        print(i, r["action"], "A", r["n"], "B", r["base"], r["delta"], r["phase"],
              "rank", r["rank"], "match", r["steps"], r["out_s"], r["out_t"])
    print("violations", list(violations(rows)))
    print("A", direct(initial, commands), "done")
    print("B", *observe_split(initial, commands, fault))
    print("audit stopped at", status)


def adaptive(transition, state):
    """Build the command list from this machine's answers, one request at a time."""
    commands = []

    def ask(command):
        nonlocal state
        commands.append(command)
        state, answer = transition(state, commands)
        if isinstance(state, Split):
            while not finished(state, commands):
                state, silent = transition(state, commands)
                assert not silent
        return answer

    first, = ask("read")
    if first < 0:
        ask(-first)
    else:
        ask(1)
        ask(1)
    last, = ask("read")
    return commands, (first, last)


def client():
    for initial in (-9, 2):
        for name, step, state in (("A", plain_step, Plain(0, initial)),
                                  ("B", split_step, Split(0, initial, 0))):
            commands, replies = adaptive(step, state)
            print(name, "start", initial, "requests", commands, "readings", replies)


def witness(fault, max_length=4):
    """Shortest public separator over the given alphabet, without inspecting private state."""
    for size in range(max_length + 1):
        for commands in product((3, 2, "read"), repeat=size):
            expected = direct(10, commands), "done"
            actual = observe_split(10, commands, fault)
            if expected != actual:
                return commands, expected, actual
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="case", required=True)
    demos = {"contexts": contexts, "motion": motion, "calls": calls,
             "choices": choices, "client": client}
    for name in (*demos, "search", "check", "write"):
        commands.add_parser(name)
    demo = commands.add_parser("handles")
    demo.add_argument("calls", nargs="?", default="fffgf", help="short word over f and g")
    demo.add_argument("--alias", action="store_true", help="bind g to f instead of calling make")
    counter = commands.add_parser("counter")
    counter.add_argument("--initial", type=int, default=10)
    counter.add_argument("--fault", choices=["stale", "spin", "early"])
    counter.add_argument("ops", nargs="*", help="sequence of integers or read")
    args = parser.parse_args()
    if args.case == "handles":
        if len(args.calls) > 32 or set(args.calls) - set("fg"):
            parser.error("use at most 32 calls, each f or g")
        handles(args.calls, args.alias)
    elif args.case == "counter":
        ops = tuple("read" if s == "read" else int(s) for s in args.ops) or (3, 2, "read")
        counters(ops, args.initial, args.fault)
    elif args.case == "search":
        for mode in (None, "stale", "spin", "early"):
            print(mode or "normal", witness(mode))
    elif args.case in ("check", "write"):
        for name, build in (("simulation", records), ("factories", factory_records)):
            path = Path(__file__).with_name("results") / (name + ".json")
            if args.case == "write":
                path.write_text(build(), encoding="utf-8")
            elif path.read_text(encoding="utf-8") != build():
                raise SystemExit(f"{name} records differ")
            else:
                print(name, "records OK")
    else:
        demos[args.case]()


if __name__ == "__main__":
    main()
