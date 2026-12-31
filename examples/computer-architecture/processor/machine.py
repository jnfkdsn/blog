"""Run a final byte image in the instruction reference and the two clocked machines."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import tempfile

from platform32 import load
from cores.compare import compare
from cores.icarus import Icarus


def report(run, seq=None):
    print("seq  pc    word      next   register          memory [mask=f]")
    for e in run.events:
        if e.status != "commit":
            print(
                f"{e.seq:3}  {e.pc:04x}  {e.status}"
                + (f" bad={e.bad:08x}" if e.bad is not None else "")
            )
            continue
        reg = f"x{e.rd[0]}={e.rd[1]:08x}" if e.rd else "-"
        a = e.access
        mem = f"{a.kind} {a.address:04x}={a.value:08x}" if a else ""
        print(f"{e.seq:3}  {e.pc:04x}  {e.word:08x}  {e.next_pc:04x}   {reg:16}  {mem}".rstrip())

    s = run.state
    print(f"{run.status}: commits={s.seq} accesses={s.accesses} a0={s.x[10]:08x} a1={s.x[11]:08x}")
    if run.status == "end":
        print(
            f"cycles to last commit: single={s.seq} multi={len(run.trace) - 1}; end probe excluded"
        )
    if seq is None:
        return
    selected = [r for r in run.trace if r.seq == seq]
    if not selected:
        print(f"seq {seq} not reached, last observed seq {run.trace[-1].seq}")
        return
    print("cycle  seq  pc    phase  transaction / effect")
    for row in selected:
        e, p = row.event, row.pins
        note = e.status if e else ""
        if p:
            note = (
                f"#{p.tx} {'W' if p.write else 'R'} {p.address:04x}"
                f" req={int(p.req)} grant={int(p.grant)} reply={int(p.reply)} {note}"
            ).rstrip()
        print(f"{row.cycle:5}  {row.seq:3}  {row.pc:04x}  {row.phase}      {note}".rstrip())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image", nargs="?", default="sum", help="sum, nested, plus, hand, revisit or a JSON path")
    p.add_argument(
        "--wait",
        nargs=2,
        type=int,
        metavar=("G", "R"),
        action="append",
        help="grant and response delays, repeat in transaction order",
    )
    p.add_argument(
        "--fail",
        nargs=2,
        type=lambda x: int(x, 0),
        metavar=("TX", "ADDR"),
        help="fail zero-based transaction TX if it accesses ADDR",
    )
    p.add_argument("--limit", type=int, default=10000, help="edge budget for the multi-cycle core")
    p.add_argument("--seq", type=int, help="expand a dynamic instruction, starting at 0")
    p.add_argument("--rtl", action="store_true")
    p.add_argument("--vcd", type=Path, help="also simulate RTL, save waveform at a new path")
    p.add_argument("--json", type=Path, help="save all observations to a new file")
    p.add_argument(
        "--probe", action="store_true", help="allow testing the unsupported instruction path"
    )
    args = p.parse_args()
    if args.seq is not None and args.seq < 0:
        p.error("expected a nonnegative instruction number")
    waits = tuple(map(tuple, args.wait or [(0, 0)]))
    fail = tuple(args.fail) if args.fail else None
    if (
        not 1 <= args.limit <= 100000
        or len(waits) > 256
        or any(not 0 <= t <= 10000 for pair in waits for t in pair)
    ):
        p.error("limit 1..100000, up to 256 pairs with delays in 0..10000")
    if fail and not (0 <= fail[0] < 2**31 and 0 <= fail[1] < 2**32):
        p.error("expected a nonnegative transaction number and a 32-bit address")
    if args.vcd and args.json and args.vcd.resolve() == args.json.resolve():
        p.error("choose distinct output paths")
    for path in (args.vcd, args.json):
        if path and path.exists():
            p.error(f"will not overwrite {path}")
    image = load(args.image, probe=args.probe)
    samples = None
    if args.rtl or args.vcd:
        with tempfile.TemporaryDirectory() as tmp:
            samples = Icarus(tmp).run(image, waits, fail, args.limit, args.vcd)
    run = compare(image, waits, fail, args.limit, samples)
    print("spec / single / multi" + (" / RTL" if samples is not None else ""))
    report(run, args.seq)
    if args.json:
        with args.json.open("x") as dest:
            # One line per edge so a first divergence is easy to locate in a diff.
            dest.write("[\n")
            for i, row in enumerate(run.trace):
                if i:
                    dest.write(",\n")
                json.dump(asdict(row), dest)
            dest.write("\n]\n")
    return 0 if run.status == "end" else 2 if run.status == "limit" else 1


if __name__ == "__main__":
    raise SystemExit(main())
