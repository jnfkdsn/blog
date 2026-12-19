"""VTC on two slots. Compare with a separate one-slot prefix scheduling problem."""

import json
from pathlib import Path

PROMPT = {"A": 5, "B": 1}
OUTPUT = {"A": 1, "B": 3}
M = 12  # maximum resident input + generated tokens, not number of slots


def events(refill=True, lift=True, turns=10):
    # Always enough memory for any two requests. No preemption.
    queue = {"A": 2 * turns + 1, "B": 2 * turns + 1 if refill else 1}
    counters = {"A": 0, "B": 0}
    service = counters.copy()
    running = []
    result = []

    def record(event):
        active = [counters[u] for u in counters if queue[u]]
        if lift:
            assert max(active) - min(active) <= max(max(PROMPT.values()), 2 * M)
        assert sum(PROMPT[u] + j for u, j in running) <= M
        result.append(
            dict(
                event=event,
                c=list(counters.values()),
                w=list(service.values()),
                waiting=[u for u in counters if queue[u]],
                batch=[u + str(j) for u, j in running],
            )
        )

    def charge(u, amount):
        counters[u] += amount
        service[u] += amount

    record("开始")
    for i in range(turns):
        if i == 5 and not refill:
            # B has no request waiting or running, A still has work in Q.
            assert queue["B"] == 0 and not running
            if lift:
                counters["B"] = max(counters["B"], counters["A"])
            queue["B"] = 2 * turns
            record("B 重新入队")
        while len(running) < 2:
            u = min((n for n in counters if queue[n]), key=lambda n: (counters[n], n))
            queue[u] -= 1
            charge(u, PROMPT[u])
            running.append((u, 0))
            record("准入 " + u)
        running = [(u, j + 1) for u, j in running]
        for u, _ in running:
            charge(u, 2)
        record("第 %d 轮解码" % (i + 1))
        running = [(u, j) for u, j in running if j < OUTPUT[u]]
    return result


def current_capacity():
    """A variant of the two-slot rule. Reserve for this step only, not to completion."""
    waiting = {
        "A": [(8, 1), (1, 2), (1, 9), (9, 1)],
        "B": [(9, 1), (9, 1), (8, 1), (1, 2), (1, 9), (9, 1)],
    }
    c = {"A": 0, "B": 0}
    batch = []  # tenant, positions so far, remaining outputs (driver only)
    trace = []
    for i in range(1, 23):
        occupied = sum(h + 1 for _, h, _ in batch)
        while len(batch) < 2:
            u = min(waiting, key=lambda x: (c[x], x))
            p, total = waiting[u][0]
            if occupied + p + 1 > 10:
                break
            waiting[u].pop(0)
            assert all(waiting.values())  # both remain backlogged
            occupied += p + 1
            c[u] += p
            batch.append((u, p, total))
        assert batch and occupied <= 10
        for u, _, _ in batch:
            c[u] += 2
        trace.append((i, occupied, c["A"], c["B"]))
        batch = [(u, h + 1, n - 1) for u, h, n in batch if n > 1]
    return trace


def cold_start(limit, age, turns=60):
    # Hot work arrives at t=0,1,..., cold only at 0. One slot, no preemption.
    pending = [(0, "C")]
    sent, t = 0, 0
    for _ in range(turns):
        while sent <= t:
            pending.append((sent, "H"))
            sent += 1

        def priority(job):
            a, x = job
            overdue = limit is not None and t - a >= limit
            if overdue:
                return (0, a, x)
            return (1, -((8 if x == "H" else 0) + age * (t - a)), a, x)

        job = min(pending, key=priority)
        pending.remove(job)
        if job[1] == "C":
            return t
        t += 1
    return None


if __name__ == "__main__":
    log = {"busy": events(), "back": events(False), "noLift": events(False, False)}
    for label, run in log.items():
        print(
            label,
            [
                (r["event"], r["c"], r["w"])
                for r in run
                if "解码" in r["event"] or "入队" in r["event"]
            ],
        )
    print("cold start", cold_start(None, 0), cold_start(5, 0), cold_start(None, 1))
    trace = current_capacity()
    print("current capacity (step, occupancy, A, B)", trace)
    assert trace[10][2:] == (34, 11) and trace[21][2:] == (34, 56)
    expected = Path(__file__).parent / "results/online/tenants.json"
    if expected.exists():
        assert json.loads(expected.read_text()) == log
