"""CPU page events. Use --input for another implementation, --check for its snapshots."""

import argparse
import json
from pathlib import Path


def example(case):
    # Each row states the event and the expected (free pages, new copies, rejected).
    # The logical oracle below needs no page numbers and never imports the allocator.
    if case == "private":
        return (
            2,
            4,
            [
                (["open", "E"], 4, 0, False),
                (["prepare", "E", [1, 2, 3, 4, 5]], 1, 0, False),
                (["commit", "E"], 1, 0, False),
                (["prepare", "E", [6]], 1, 0, False),
                (["abort", "E"], 1, 0, False),
                (["prepare", "E", [60, 7, 8]], 0, 0, False),
                (["commit", "E"], 0, 0, False),
                (["prepare", "E", [9]], 0, 0, True),
                (["drop", "E"], 4, 0, False),
            ],
        )
    cap = 4 if case in {"overlap", "pinned"} else 3
    rem = cap - 2
    steps = [
        (["open", "P"], cap, 0, False),
        (["prepare", "P", list(range(31))], rem, 0, False),
        (["commit", "P"], rem, 0, False),
        (["fork", "P", "B"], rem, 0, False),
        (["fork", "P", "G"], rem, 0, False),
        (["drop", "P"], rem, 0, False),
    ]
    if case == "pinned":
        steps.append((["pin", "B", "read"], 2, 0, False))
    steps.append((["prepare", "B", [401]], rem - 1, 1, False))
    if case == "retry":
        steps.extend(
            [
                (["prepare", "G", [402]], 0, 0, True),
                (["abort", "B"], 1, 0, False),
                (["prepare", "B", [401]], 0, 1, False),
            ]
        )
    if case == "overlap":
        steps.extend(
            [
                (["prepare", "G", [402]], 0, 1, False),
                (["commit", "B"], 0, 0, False),
                (["commit", "G"], 1, 0, False),
            ]
        )
    else:
        steps.extend(
            [
                (["commit", "B"], rem - 1, 0, False),
                (["prepare", "G", [402]], 0, int(case == "pinned"), False),
                (["commit", "G"], 0, 0, False),
            ]
        )
    if case == "pinned":
        steps.append((["complete", "read"], 1, 0, False))
    steps.extend(
        [
            (["drop", "B"], cap - 2, 0, False),
            (["drop", "G"], cap, 0, False),
        ]
    )
    return 16, cap, steps


def replay(case, *, reverse=False):
    from engine.pages import Pool

    width, cap, steps = example(case)
    pool = Pool(cap, width, reversed(range(cap)) if reverse else None)
    data = [[None] * width for _ in range(cap)]
    pins = {}
    for event, *_ in steps:
        op, name, *args = event
        copies = 0
        refused = False

        def copy(src, dst, valid):
            nonlocal copies
            copies += 1
            data[dst][:valid] = data[src][:valid]

        def contents(tables):
            return {
                key: [
                    data[p][i] for p, i in (t.locate(j, width) for j in range(t.length))
                ]
                for key, t in tables.items()
            }

        if op == "prepare":
            old = pool.current(name).length
            values = args[0]
            try:
                t = pool.reserve(name, len(values), copy)
            except MemoryError:
                refused = True
            else:
                for j, v in enumerate(values, old):
                    p, i = t.locate(j, width)
                    data[p][i] = v
        elif op in ("commit", "abort"):
            pool.finish(name, pool.pending[name], abort=op == "abort")
        elif op == "pin":
            pins[args[0]] = pool.pin(name)
        elif op == "complete":
            pool.complete(pins.pop(name)[0])
        elif op == "fork":
            pool.fork(name, args[0])
        elif op == "open":
            pool.open(name)
        elif op == "drop":
            pool.drop(name)
        else:
            raise ValueError(op)
        result = dict(
            published=contents(pool.tables),
            staged=contents(pool.pending),
            reads=contents({k: t for k, (_, t) in pins.items()}),
            free=len(pool.free()),
            copies=copies,
            refused=refused,
        )
        extra = dict(
            event=event[:2] if op == "prepare" else event,
            owners={k: list(t.pages) for k, t in pool.tables.items()},
            drafts={k: list(t.pages) for k, t in pool.pending.items()},
            refs=pool.refs[:],
            readers=pool.readers[:],
            free=pool.free(),
            copies=copies,
            refused=refused,
        )
        yield result, extra


def check(case, submitted):
    """Compare with immutable logical prefixes and hand-derived capacity bounds."""
    _, _, steps = example(case)
    if not isinstance(submitted, list) or len(submitted) != len(steps):
        raise ValueError(f"expected {len(steps)} snapshots")
    live, new, reads = {}, {}, {}
    for i, ((event, free, copies, refused), got) in enumerate(zip(steps, submitted), 1):
        op, name, *args = event
        if op == "open":
            live[name] = []
        elif op == "fork":
            live[args[0]] = live[name]
        elif op == "drop":
            del live[name]
        elif op == "pin":
            reads[args[0]] = live[name]
        elif op == "complete":
            del reads[name]
        elif op == "prepare" and not refused:
            new[name] = live[name] + args[0]
        elif op == "commit":
            live[name] = new.pop(name)
        elif op == "abort":
            del new[name]
        expected = dict(
            published=live,
            staged=new,
            reads=reads,
            free=free,
            copies=copies,
            refused=refused,
        )
        if not isinstance(got, dict) or got.keys() != expected.keys():
            raise ValueError(f"event {i}: expected keys {list(expected)}")
        for k, v in expected.items():
            if json.dumps(got[k], sort_keys=True) != json.dumps(v, sort_keys=True):
                raise ValueError(
                    f"event {i} {op} {name}: {k} expected {v}, got {got[k]}"
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", choices=["private", "serial", "overlap", "retry", "pinned"])
    output = p.add_mutually_exclusive_group()
    output.add_argument("--input", action="store_true")
    output.add_argument("--check", type=Path)
    output.add_argument("--json", action="store_true")
    a = p.parse_args()
    width, cap, steps = example(a.case)
    if a.input:
        print(json.dumps(dict(width=width, pages=cap, events=[s[0] for s in steps])))
    elif a.check:
        check(a.case, json.loads(a.check.read_text()))
        print(a.case, "matched", len(steps), "events")
    else:
        states, physical = zip(*replay(a.case))
        check(a.case, list(states))
        if a.json:
            print(json.dumps(states))
        else:
            for i, row in enumerate(physical, 1):
                print(
                    i,
                    *row["event"],
                    "refused" if row["refused"] else "",
                    "tables",
                    row["owners"],
                    "drafts",
                    row["drafts"],
                    "copies",
                    row["copies"],
                    "refs",
                    row["refs"],
                    "readers",
                    row["readers"],
                    "free",
                    row["free"],
                )
