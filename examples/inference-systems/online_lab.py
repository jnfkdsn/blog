"""Exactly one dispatch per turn, using the same replay loop as the GPU study.

Policy sees only Ready records and any statistics or oracle explicitly supplied.
One prompt token per job in the length study. One output per job in the tenant study.
"""
from collections import Counter, deque
from itertools import accumulate

from compare import replay, rows, stats
from engine.pages import reuse
from unknown import aged


class Unit:
    def __init__(self, rank=None):
        self.rank = rank
        self.levels = [deque()]
        self.enqueued = set()
        self.served = Counter()

    def feedback(self, ready):
        # New jobs join the highest queue. Each level offers 1,2,4,... more steps.
        alive = {r.name for r in ready}
        for r in ready:
            if r.name not in self.enqueued:
                self.levels[0].append(r.name)
                self.enqueued.add(r.name)
        for k, q in enumerate(self.levels):
            while q and q[0] not in alive:
                q.popleft()
            if q:
                i = q[0]
                self.served[i] += 1
                if self.served[i] == 2 ** (k + 1) - 1:
                    if len(self.levels) == k + 1:
                        self.levels.append(deque())
                    self.levels[k + 1].append(q.popleft())
                return i
        raise AssertionError("lost ready job")

    def __call__(self, ready, free, budget, width, chunk, policy):
        assert budget == 1 and free and all(r.peak is None for r in ready)
        assert all(r.done == r.known - 1 for r in ready)
        if self.rank is None:
            i = self.feedback(ready)
        else:
            i = min(ready, key=lambda r: self.rank(int(r.name), r.done)).name
        return [], [(i, 1)]


def trial(jobs, rank):
    ts = replay(jobs, "unit", lambda t: 1, planner=Unit(rank), budget=1)
    assert not any(t["evict"] for t in ts)
    return "".join(chr(65 + int(t["spans"][0][0])) for t in ts), stats(jobs, ts)["flow"]


def choices():
    jobs = [[0, 1, 6], [1, 1, 2], [2, 1, 1]]
    for name, rank in [
        ("FCFS", lambda i, n: i),
        ("SJF (oracle)", lambda i, n: -1 if n else jobs[i][2]),
        ("SRPT (oracle)", lambda i, n: jobs[i][2] - n),
        ("LAS", lambda i, n: n),
        ("MLFQ", None),
    ]:
        print(name, *trial(jobs, rank))

    lengths = [1] * 9 + [21]
    for b in (2, 4):
        for mode in ("mean", "probe", "oracle"):
            totals = []
            first = []
            for a in (1, 21):
                # Allocate the true-size array to the oracle only.
                if mode == "oracle":
                    rank = lambda i, n: (a, b)[i] - n
                elif mode == "probe":
                    rank = lambda i, n: (0 if n == 0 else 21 - n) if i == 0 else b - n
                else:
                    rank = lambda i, n: aged(lengths, n) if i == 0 else b - n
                seq, total = trial([[0, 1, a], [0, 1, b]], rank)
                first.append(seq[0])
                totals.append(total)
            assert mode == "oracle" or first[0] == first[1]
            print("B", b, mode, "".join(first), totals, (9 * totals[0] + totals[1]) / 10)


def serial_restart(lengths):
    """A single slot. Even a successful attempt reserves the rest of its slice."""
    ready, width, t = list(lengths), 1, 0
    end = []
    while ready:
        left = []
        for size in ready:
            if size <= width:
                end.append(t + size)
            else:
                left.append(size)
            t += width
        width *= 2
        ready = left
    return sum(end), sum(accumulate(sorted(lengths)))


class Accounts:
    """Serial admission. One whole prompt plus its only output, no preemption."""
    def __init__(self, owners, basis, lift):
        self.owner = owners
        self.basis, self.lift = basis, lift
        self.c, self.w = Counter(), Counter()
        self.waiting = set()
        self.log = []

    def __call__(self, ready, free, budget, width, chunk, policy):
        first = {}
        for r in ready:
            first.setdefault(self.owner[r.name], r)
        assert not self.log or (self.waiting and set(first) >= self.waiting)
        # In this experiment at least one tenant remains queued until the end.
        if self.lift and self.waiting:
            floor = min(self.c[u] for u in self.waiting)
            for u in first.keys() - self.waiting:
                self.c[u] = max(self.c[u], floor)
        u = min(first, key=lambda x: (self.c[x], x))
        r = first[u]
        n = r.known - r.done
        assert n <= min(budget, chunk) and free * width >= n
        charge = (r.known if self.basis == "logical" else n) + 2
        self.c[u] += charge
        self.w[u] += charge
        self.waiting = {self.owner[s.name] for s in ready if s.name != r.name}
        self.log.append((u, tuple(self.c[x] for x in "AB"),
                         tuple(self.w[x] for x in "AB"), sorted(self.waiting)))
        return [], [(r.name, n)]


def accounting(basis, return_at=0, lift=True):
    # Warm histories are private copies of an already available matching page.
    common = [0] * 16
    prompt = common + [0]
    h = reuse(common, prompt, 16)[2]
    assert h == 16 and reuse([], prompt, 16)[2] == 0
    # Many A jobs and an initial B job. Then a batch from B, possibly after a break.
    stream = [(0, "A")] * 60 + [(0, "B")] + [(return_at, "B")] * 59
    owners = {str(i): u for i, (_, u) in enumerate(stream)}
    jobs = [[at, len(prompt), 1] for at, u in stream]
    plan = Accounts(owners, basis, lift)
    ts = replay(jobs, "accounts", rows, planner=plan,
                initial={i: h for i, u in owners.items() if u == "A"})
    assert all(not t["evict"] and len(t["delivered"]) == 1 for t in ts)
    assert stats(jobs, ts)["extra"] == 0
    assert [rows(t) for t in ts] == [1 if u == "A" else 17 for u, *_ in plan.log]
    return [(t["end"], *log) for t, log in zip(ts, plan.log, strict=True)]


if __name__ == "__main__":
    choices()
    print("restart / SJF", serial_restart([8, 1, 1, 1, 1]))
    for basis in ("logical", "rows"):
        trace = accounting(basis)
        assert all(waiting == ["A", "B"] for *_, waiting in trace[:8])
        print(basis, "".join(t[1] for t in trace[:8]), trace[7])
    for lift in (False, True):
        trace = accounting("rows", return_at=30, lift=lift)
        print("lift", lift, [r for r in trace if 29 <= r[0] < 69])
