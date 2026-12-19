"""Offline references, censored stopping, and unit-round KV occupancy. No GPU."""

from itertools import permutations
from math import gcd
from statistics import mean


def serial(arrivals, sizes):
    def total(order):
        t = cost = 0
        for i in order:
            t = max(t, arrivals[i]) + sizes[i]
            cost += t - arrivals[i]
        return cost

    orders = list(permutations(range(len(sizes))))
    return total(orders[0]), min(map(total, orders))


def aged(lengths, generated):
    return mean(n - generated for n in lengths if n > generated)


def run(hidden, ranking):
    # Only the driver observes true lengths. No release after time zero.
    seen = {i: 0 for i in hidden}
    log = []
    for t in range(1, sum(hidden.values()) + 1):
        i = min(seen, key=lambda i: (ranking(i, seen[i]), i))
        seen[i] += 1
        stop = seen[i] == hidden[i]
        log.append((i, stop))
        if stop:
            del seen[i]
    return log, sum(t for t, (_, end) in enumerate(log, 1) if end)


def peak(k, tau, s):
    return s * k + (tau * k + tau + k - gcd(tau, k)) // 2


def occupancy(k, tau, s, n):
    starts = [i * tau // k for i in range(n)]
    return [
        sum(s + t - a + 1 for a in starts if a <= t < a + tau)
        for t in range(starts[-1] + tau)
    ]


def stages(lengths, s, capacity):
    """Powers-of-two specialization. Reserve the whole SPS calendar each phase."""
    tau, time, total = 1, 0, 0
    assert capacity - s >= max(lengths) and (capacity - s) & (capacity - s - 1) == 0
    todo = list(enumerate(lengths))
    while todo:
        k = max(j for j in range(1, capacity + 1) if peak(j, tau, s) <= capacity)
        begin = [i * tau // k for i in range(len(todo))]
        end = [time + a + min(tau, n) for a, (_, n) in zip(begin, todo)]
        complete = {i: t for t, (i, n) in zip(end, todo) if n <= tau}
        print("slice", tau, "k", k, "offsets", begin, "finished", complete)
        total += sum(complete.values())
        time += begin[-1] + tau
        todo = [(i, n) for i, n in todo if n > tau]
        tau *= 2
    return total


if __name__ == "__main__":
    for m in range(4):
        print("short", m, "fifo/best", serial([0] + [1] * m, [6] + [1] * m))
    lengths = [1] * 9 + [21]
    print("mean remaining", [aged(lengths, t) for t in (0, 1, 2)])
    for n in (1, 21):
        print(
            "A size",
            n,
            run({"A": n, "B": 4}, lambda i, t: aged(lengths, t) if i == "A" else 4 - t),
        )
    for k in range(1, 19):
        for tau in range(1, 25):
            for s in (0, 1, 4):
                assert max(occupancy(k, tau, s, 3 * k)) == peak(k, tau, s)
    print("stagger", occupancy(5, 5, 0, 15))
    print("total", stages([8, 1, 1, 1, 1], 8, 16))
    print("total", stages([2, 3, 1, 4, 2, 4], 2, 6))
