"""Chapter 16–20 experiments. All addresses in the processor are byte addresses."""

from argparse import ArgumentParser
from dataclasses import asdict, replace
import json

from cores.pipe_check import check
from memory.blocking import Timing, simulate
from memory.cache import Layout, replay
from memory.requests import Request, Service, issue
from platform32 import Access, load


def words(image, args, pairs):
    data = bytearray(image.initial)
    for address, value in pairs:
        if not 0x2000 <= address <= 0x2FFC or address % 4:
            raise ValueError("word outside the data area")
        data[address : address + 4] = value.to_bytes(4, "little")
    return replace(image, args=args, initial=bytes(data))


def stride(step):
    if step < 4 or step % 4 or 4 * step >= 0x300:
        raise ValueError("five distinct aligned words below the output required")
    return words(
        load("sum"), (0x2000, 5, 0x2300, step), [(0x2000 + i * step, i + 2) for i in range(5)]
    )


def matrix(rows, cols, pitch, height):
    if not (
        1 <= rows
        and 1 <= cols
        and 1 <= height <= rows
        and cols * 4 <= pitch <= 4096
        and pitch % 4 == 0
        and (rows - 1) * pitch + 4 * cols <= 4096
    ):
        raise ValueError("need positive nonoverlapping rows, aligned pitch and 1 <= height <= rows")
    args = (0x2000, rows, cols, pitch, height)
    return words(
        load("columns"),
        args,
        [(0x2000 + i * pitch + j * 4, i * cols + j + 1) for i in range(rows) for j in range(cols)],
    )


def experiment(image, timing=Timing(), fail=None):
    """Only successful W events supply the offline trace. Faults remain visible on M."""
    plain = check(image, fail=fail, limit=20000)
    run, bus = simulate(image, timing, fail=fail)
    if plain.status == "limit" or run.status == "limit":
        raise TimeoutError("no terminal event in the observation window")
    commits = [r.event for r in plain.trace if r.event]
    if commits != [r.event for r in run.trace if r.event]:
        raise AssertionError("the timed program changed")
    accesses = [e.access for e in commits if e.access]
    cache, rows = replay(image.initial, accesses, timing.layout)
    if cache.snapshot() != run.state.mem or any(
        word != a.value for (_, word, _, _), a in zip(rows, accesses) if a.kind == "R"
    ):
        raise AssertionError("replay disagrees with the ISA")
    if [h for _, h, failed in bus.history if not failed] != [row[0] for row in rows]:
        raise AssertionError("online and offline lookups disagree")
    return plain, run, bus, rows


def summary(image, timing=Timing(), detail=False, fail=None):
    plain, run, bus, rows = experiment(image, timing, fail)
    cache = bus.cache
    hits = {h.tx: (dist, why) for h, _, dist, why in rows}
    if detail:
        print("edge  tx    operation  block  set  distance  observation")
        for t, h, failed in bus.history:
            p = run.trace[t - 1].pins
            d, reason = (None, "error") if failed else hits[h.tx]
            print(
                f"{t:4} {h.tx:3}     {'W' if p.write else 'R'}@{p.address:04x}"
                f"    {p.address // timing.layout.size:4}   {h.index:2}    {str(d):>4}    {reason}"
            )
        for t in cache.traffic:
            print(f"{t.cycle:4} {t.tx:3}     {t.kind} @{t.address:04x} {t.size} B")
    before = len(cache.traffic)
    lower = sum(t.size for t in cache.traffic)
    cache.drain()
    if cache.lower != run.state.mem:
        raise AssertionError("drain lost data")
    drain = sum(t.size for t in cache.traffic[before:])
    misses = sum(not h.hit for h, *_ in rows)
    r = dict(
        status=run.status,
        committed=run.state.seq,
        a0=run.state.x[10],
        accesses=len(rows),
        misses=misses,
        traffic=lower,
        drain=drain,
        plain=plain.last_commit,
        cached=run.last_commit,
        terminal=len(run.trace),
    )
    return r


def policies():
    ops = [Access("W", 8192, 42), Access("W", 8196, 9), Access("R", 8256, 0), Access("R", 8192, 0)]
    for write in ("back", "through"):
        for allocate in (True, False):
            cache, rows = replay(load("evict").initial, ops, Layout(write=write, allocate=allocate))
            yield dict(
                write=write,
                allocate=allocate,
                reads=[row[1] for row in rows[2:]],
                traffic=[asdict(t) for t in cache.traffic],
            )


def flow(lines, cfg, chain=False):
    req = [Request(q, (i - 1,) if chain and i else ()) for i, q in enumerate(lines)]
    vs, fs = issue(req, cfg)
    return dict(
        done=max(v.done for v in vs), visits=[asdict(v) for v in vs], fills=[asdict(f) for f in fs]
    )


def bandwidth(n, count, chain=False):
    vs, fs = issue(
        [Request(i, (i - 1,) if chain and i else ()) for i in range(count)], Service(entries=n)
    )
    times = [v.done for v in vs]
    return dict(
        entries=n,
        chain=chain,
        first=times[0],
        last=times[-1],
        mean_occupancy_time=sum(m.done - m.enter for m in fs) / count,
        last_ten=times[-10:],
    )


def events():
    plain, run, bus, rows = experiment(load("evict"))
    return dict(
        traffic=[asdict(t) for t in bus.cache.traffic],
        cycles=[
            dict(
                t=r.cycle,
                action=r.action,
                m=r.slots[3],
                w=r.slots[4],
                tx=r.pins.tx if r.pins else None,
                response=bool(r.pins and r.pins.reply),
                access=asdict(r.event.access) if r.event and r.event.access else None,
            )
            for r in run.trace
            if r.pins or r.event and r.event.access
        ],
    )


def streams(k, count=100):
    """Interleave k chains over the same increasing sequence of line IDs."""
    if not 1 <= k <= count:
        raise ValueError("want 1..count independent chains")
    reqs = [Request(i, (i - k,) if i >= k else ()) for i in range(count)]
    visits, _ = issue(reqs, Service(entries=20))
    return dict(chains=k, last=visits[-1].done, first=[v.done for v in visits[:12]])


def samples():
    return dict(
        evict=events(),
        chains=[streams(k) for k in (1, 2, 4, 10, 100)],
        policies=list(policies()),
        groups={
            key: flow([0, 0, 1, 0], Service(entries=e, targets=t, latency=6, burst=2))
            for key, e, t in [("two", 2, 4), ("one", 1, 4), ("single", 2, 1)]
        },
        banks={
            key: flow([0, 2, 4, 1], Service(channels=c, banks=b, burst=4))
            for key, b, c in [("one", 1, 1), ("two", 2, 1), ("parallel", 2, 2)]
        },
        stream=[
            bandwidth(n, 100, dep)
            for n, dep in [(1, False), (4, False), (10, False), (20, False), (20, True)]
        ],
        tiles=[
            dict(pitch=p, height=h, **summary(matrix(4, 4, p, h)))
            for p in [16, 64, 68, 80]
            for h in [1, 2, 3, 4]
        ],
    )


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument(
        "case",
        choices=[
            "stride",
            "matrix",
            "image",
            "policies",
            "groups",
            "chains",
            "banks",
            "stream",
            "samples",
        ],
    )
    p.add_argument("--image", default="evict")
    p.add_argument("--fail", nargs=2, type=lambda v: int(v, 0), metavar=("TX", "ADDRESS"))
    p.add_argument(
        "--matrix",
        type=int,
        nargs=4,
        metavar=("ROWS", "COLS", "PITCH", "HEIGHT"),
        default=(4, 4, 64, 4),
    )
    p.add_argument(
        "--layout", type=int, nargs=3, metavar=("SETS", "WAYS", "BYTES"), default=(4, 1, 16)
    )
    p.add_argument("--service", type=int, nargs=2, metavar=("FILL", "SPILL"), default=(6, 4))
    p.add_argument("--detail", action="store_true")
    args = p.parse_args()
    if args.case in ("policies", "banks", "chains", "groups", "stream", "samples"):
        case = samples()
        print(
            json.dumps(
                case if args.case == "samples" else case[args.case],
                indent=None if args.case == "samples" else 2,
            )
        )
        return
    timing = Timing(Layout(*args.layout), *args.service)
    failure = tuple(args.fail) if args.fail else None
    if args.case == "stride":
        for step in (4, 16, 64):
            print(step, summary(stride(step), timing, args.detail, failure))
    else:
        image = load(args.image) if args.case == "image" else matrix(*args.matrix)
        print(summary(image, timing, args.detail, failure))


if __name__ == "__main__":
    main()
