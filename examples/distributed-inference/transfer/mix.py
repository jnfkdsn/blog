"""A paired scheduling model. Times in ms are assumptions, not a GPU trace."""
from argparse import ArgumentParser
from itertools import pairwise


def run(chunk, transfer=None, together=False):
    # At 0 each old request has just received one token. 12 remain for each.
    # One new 1024-token prompt asks for four outputs. No migration of old KV.
    assert chunk>0
    split = transfer is not None
    deliveries = {"A": [0], "B": [0], "N": []}
    ticks = []
    ready = float("inf")
    for gpu, old in enumerate([[], ["A", "B"]] if split or together else [["A"], ["B"]]):
        remaining = 1024 if gpu == 0 else 0
        now = 0
        while True:
            active = [name for name in old if len(deliveries[name]) < 13]
            if now >= ready and len(deliveries["N"]) < 4 and gpu == int(split):
                active.append("N")
            p = min(chunk, remaining)
            if not active and not p:
                if gpu == int(split) and len(deliveries["N"]) < 4:
                    now = ready
                    continue
                break
            end = now + 1 + max(p/128, len(active))
            ticks.append((gpu, now, end, p, "".join(active)))
            for name in active:
                deliveries[name].append(end)
            now = end
            remaining -= p
            if p and not remaining:
                deliveries["N"].append(now)
                ready = now + (transfer or 0)
    assert [len(v) for v in deliveries.values()] == [13, 13, 4]
    assert sum(t[3] for t in ticks) == 1024
    old_gaps = [b-a for name in ("A", "B") for a, b in pairwise(deliveries[name])]
    new = deliveries["N"]
    gaps = [b-a for a, b in pairwise(new)]
    return dict(times=new, old_max=max(old_gaps), new_max=max(gaps),
                late=sum(x > 4 for x in old_gaps + gaps), ticks=ticks)


def burst():
    # N and M have a tight 9 ms TTFT. The second arrives at 13. P and the
    # link each run FIFO. Check all no-migration alternatives in the text.
    issued = {"N":0, "M":13}
    ready, ends = {}, {"A":[0],"B":[0]}
    now = wire = 0
    for req, arrival in issued.items():
        now = max(now, arrival) + 1 + 1024/128
        ends[req] = [now]
        wire = max(wire, now) + 5
        ready[req] = wire
    now = 0
    while len(ends["A"])<13 or min(len(ends[n]) for n in issued)<4:
        batch = [k for k, t in ends.items() if (k in issued and ready[k]<=now and len(t)<4)
                 or (k not in issued and len(t)<13)]
        assert batch
        now += 1+len(batch)
        for k in batch:
            ends[k].append(now)
    return ends


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("--wire", type=int, default=5)
    p.add_argument("--trace", action="store_true")
    args = p.parse_args()
    assert args.wire >= 0
    for wire, pair in ((None, False), (None, True), (args.wire, False)):
        for size in (1024, 512, 256, 128, 64):
            data = run(size, wire, pair)
            ticks = data.pop("ticks")
            print("mixed-pair" if pair else "mixed" if wire is None else "split", size, data)
            if args.trace:
                print(ticks)
    print("two arrivals, split, wire fixed at 5 ms", burst())
