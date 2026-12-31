"""Run an image through the checked five-stage processor."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from cores.pipe_check import check
from platform32 import load


def describe(e):
    if e.status != "commit":
        bad = "" if e.bad is None else f" bad={e.bad:08x}"
        return f"{e.pc:04x} {e.status}{bad}"
    text = f"#{e.seq} {e.pc:04x}->{e.next_pc:04x}"
    if e.rd:
        text += f" x{e.rd[0]}={e.rd[1]:08x}"
    if e.access:
        a = e.access
        text += f" {a.kind}[{a.address:04x}]={a.value:08x}"
    return text


def report(run, window):
    print("cycle    F    D    X    M    W  action       X inputs / port / W event")
    for r in run.trace:
        if not window[0] <= r.cycle <= window[1]:
            continue
        slots = " ".join(f"{str(i or '-'):>4}" for i in r.slots)
        notes = []
        for src in r.sources:
            who = src.via + (str(src.owner) if src.owner else "")
            notes.append(f"x{src.reg}={src.value:x}/{who}")
        if r.target is not None:
            notes.append(f"want={r.target:04x}")
        p = r.pins
        if p:
            notes.append(
                f"tx{p.tx}:{'W' if p.write else 'R'}@{p.address:04x}"
                f" {int(p.req)}{int(p.grant)}{int(p.reply)}" + (" fail" if p.error else "")
            )
        if r.kill:
            notes.append("kill=" + ",".join(map(str, r.kill)))
        if r.event:
            notes.append(describe(r.event))
        print(f"{r.cycle:5} {slots}  {r.action:12} {' '.join(notes)}".rstrip())
    s = run.state
    print(
        f"{run.status}: commits={s.seq} accesses={s.accesses} "
        f"last_commit={run.last_commit} observed={len(run.trace)} next_pc={s.pc:04x}"
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("image", nargs="?", default="sum")
    ap.add_argument("--wait", nargs=2, type=int, metavar=("G", "R"), action="append")
    ap.add_argument("--fail", nargs=2, type=lambda n: int(n, 0), metavar=("TX", "ADDR"))
    ap.add_argument("--window", nargs=2, type=int, metavar=("FIRST", "LAST"))
    ap.add_argument("--one-port", action="store_true", help="give data priority over fetch")
    ap.add_argument("--limit", type=int, default=10000)
    ap.add_argument("--probe", action="store_true", help="admit unsupported encodings")
    ap.add_argument("--json", type=Path, help="new file, entire observed prefix")
    args = ap.parse_args()
    waits = args.wait or [(0, 0)]
    if len(waits) > 256 or not 1 <= args.limit <= 100000:
        ap.error("at most 256 delay pairs, limit 1..100000")
    if args.fail and (args.fail[0] < 0 or not 0 <= args.fail[1] < 2**32):
        ap.error("expected nonnegative transaction and 32-bit address")
    if args.window and not 1 <= args.window[0] <= args.window[1]:
        ap.error("window must be positive and ordered")
    try:
        image = load(args.image, probe=args.probe)
        run = check(
            image, waits, tuple(args.fail) if args.fail else None, args.limit, args.one_port
        )
        report(run, args.window or (1, args.limit))
        if args.json:
            with args.json.open("x") as f:
                print("[", file=f)
                for k, row in enumerate(run.trace):
                    print(json.dumps(asdict(row)) + ("," if k + 1 < len(run.trace) else ""), file=f)
                print("]", file=f)
    except AssertionError as err:
        ap.exit(3, f"mismatch: {err}\n")
    except (ValueError, OSError) as err:
        ap.error(str(err))
    return 0 if run.status == "end" else 2 if run.status == "limit" else 1


if __name__ == "__main__":
    raise SystemExit(main())
