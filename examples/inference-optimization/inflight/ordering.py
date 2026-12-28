"""Finite schedules for Chapters 17 and 18. No CUDA, threads or races."""

from heapq import heappush, heappop


def allocate(windows):
    """Minimum slots for fixed nonempty half-open intervals of one size."""
    slots, placement = [], {}
    for i, (begin, end) in sorted(enumerate(windows), key=lambda row: row[1][0]):
        if begin >= end:
            raise ValueError("interval must have positive length")
        slot = heappop(slots)[1] if slots and slots[0][0] <= begin else len(slots)
        heappush(slots, (end, slot))
        placement[i] = slot
    return [placement[i] for i in range(len(windows))]


# Three streams, batches 0 and 2 use the same slot. The remaining edges
# include every stream's FIFO order and every batch's data flow.
edges = [(s + str(i), s + str(i + 1)) for s in "HCD" for i in (0, 1)]
edges += [(s + i, t + i) for i in "012" for s, t in ("HC", "CD")]
reuse = [("C0", "H2"), ("D0", "C2")]


def orders(rules, done=()):
    """Enumerate total orders over all endpoints of the given edges."""
    remaining = {x for pair in rules for x in pair} - set(done)
    if not remaining:
        yield done
        return
    for v in sorted(remaining):
        if all(a in done for a, b in rules if b == v):
            yield from orders(rules, done + (v,))


def simulate(order):
    """The original nine H/C/D operations only. Adapt data effects for other graphs."""
    x, y, received = [None] * 2, [None] * 2, [None] * 3
    for op, id_ in order:
        i = int(id_)
        if op == "H":
            x[i % 2] = i
        elif op == "C":
            y[i % 2] = x[i % 2]
        elif op == "D":
            received[i] = y[i % 2]
    return received


def delivery():
    # Copy is in flight. Batch 2 has two readers of y, download and inspection.
    submitted = (("A", 7, 12), ("B", 4, 3))  # name, incarnation, expected output index
    result = (11, 882)
    active = {"A": (7, 12), "B": (4, 3)}
    del active["A"]
    active["A"] = (8, 0)
    current_order = ["B", "A"]
    pending = {"download", "inspection"}
    assert pending
    pending.remove("download")
    assert pending  # device output cannot be overwritten yet
    wrong = list(zip(current_order, result))
    ok = []
    for (req, gen, index), token in zip(submitted, result, strict=True):
        if active.get(req) == (gen, index):
            ok.append((req, token))
            active[req] = (gen, index + 1)
    assert ok == [("B", 882)] and active["A"] == (8, 0)
    pending.remove("inspection")
    assert not pending
    print("index only", wrong, "published", ok, "next", active)


def main():
    print("known intervals", allocate([(0, 7), (1, 3), (3, 5), (5, 8)]))
    for drop in (None, *reuse):
        legal = list(orders(edges + [e for e in reuse if e != drop]))
        wrong = [p for p in legal if simulate(p) != [0, 1, 2]]
        assert bool(wrong) == bool(drop)
        print("omit", drop, "orders", len(legal), "wrong", len(wrong))
        if wrong:
            print(*wrong[0], "returned", simulate(wrong[0]))
    delivery()
    draws = [0.15, 0.85, 0.25]
    for rows in ("AC", "A_C"):
        pairs = [(r, int(u >= 0.6)) for r, u in zip(rows, draws) if r != "_"]
        print("shared draws", rows, pairs)
    # Two expert jobs have values 2 and 6. A zero sentinel enters the mean.
    print("mean", sum([2, 6]) / 2, "with sentinel", sum([2, 6, 0]) / 3)


if __name__ == "__main__":
    main()
