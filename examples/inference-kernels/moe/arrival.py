"""Readiness, not a communication benchmark. Intervals are in model time units."""
# A and B require both experts. C and D require just E1 in this sparse return log.
# Other contributions have already arrived.
pieces = [(0, "A", 0), (0, "B", 0), (1, "A", 1), (1, "C", 1),
          (5, "B", 1), (5, "D", 1)]


def replay(split, startup, late, barrier=False):
    ready = {(t, e): (late if r == 5 else r) for r, t, e in pieces}
    groups = [[("A",0),("B",0)], [("A",1),("C",1)], [("B",1),("D",1)]]
    if not split:
        groups = [groups[0], groups[1]+groups[2]]
    done = {}
    t = max(ready.values()) if barrier else 0
    events = []
    for group in groups:
        t = max(t, max(ready[p] for p in group))
        end = t + startup + 2  # one tile holds four rows
        events.append((t, end))
        for p in group:
            assert p not in done
            done[p] = end
        t = end
    assert done.keys() == ready.keys()
    return events, {x: max(done[p] for p in done if p[0] == x) for x in "ABCD"}


if __name__ == "__main__":
    for late in (5, 8):
        for barrier, split in [(True,False),(False,False),(False,True)]:
            print(late, barrier, split, *replay(split, 1, late, barrier))
