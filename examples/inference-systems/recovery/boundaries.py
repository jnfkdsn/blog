"""Chapters 25 and 26. Executable small model and intersection oracle."""
from dataclasses import dataclass, replace
from itertools import product


@dataclass(frozen=True)
class History:
    t: int = 0
    matrix: int = 0
    last: int = 0
    groups: tuple = ()
    pending: tuple = ()


def step(h, x):
    assert h.t == 3 * len(h.groups) + len(h.pending) and len(h.pending) < 3
    filtered = 2 * x + h.last
    matrix = (h.matrix + filtered) % 7
    tail, groups = h.pending + (x,), h.groups
    if len(tail) == 3:
        groups += (sum(tail),)
        tail = ()
    new = History(h.t + 1, matrix, x, groups, tail)
    return new, matrix + sum(groups) + x


def replay(state, ids):
    out = []
    for x in ids:
        state, y = step(state, x)
        out.append(y)
    return state, out


GROUPS = [{0, 2, 6}, {0, 2, 4}, {0, 2, 3, 5}]


def meet(groups, upper):
    # Repeated lookups must see the same groups and the same boundaries.
    groups = tuple(frozenset(g) for g in groups)
    assert upper >= 0 and all(0 in g for g in groups)
    rounds = []
    while True:
        before = upper
        trace = []
        for g in groups:
            upper = max(x for x in g if x <= upper)
            trace.append(upper)
        rounds.append(trace)
        if upper == before:
            return upper, rounds


def reachable(direct, inputs, limit):
    # One common forward pass. Inputs names are 1-based; 0 is always a start.
    inputs = frozenset(inputs)
    ready = {p for p in direct if p <= limit}
    for t in range(1, limit + 1):
        if t in inputs and t - 1 in ready:
            ready.add(t)
    return sorted(ready)


def demo():
    a, _ = replay(History(), [1, 2])
    b, _ = replay(History(), [8, 2])
    assert replace(b, pending=a.pending) == a
    assert step(a, 3)[1] != step(b, 3)[1]
    for h in (a, b):
        print(h, 'then 3:', step(h, 3))

    xs = [1, 2, 3, 4, 5, 6]
    two, _ = replay(History(), xs[:2])
    six, _ = replay(History(), xs)
    branch = [9, 4]
    ok, y = replay(two, xs[2:4] + branch)
    full, ref = replay(History(), xs[:4] + branch)
    wrong, z = replay(six, branch)
    assert ok == full and y[-2:] == ref[-2:] and z != ref[-2:]
    print('branch at 4', 'replayed', y[-2:], 'from scratch', ref[-2:], 'from 6', z)

    cases = [{0} | {i + 1 for i in range(4) if mask >> i & 1} for mask in range(16)]
    checks = 0
    for gs in product(cases, repeat=3):
        for limit in range(5):
            result, path = meet(gs, limit)
            assert result == max(p for p in set.intersection(*gs) if p <= limit)
            assert len(path) <= limit + 1
            checks += 1
    assert checks == 20480
    print('checked', checks)
    assert meet((iter(g) for g in GROUPS), 6) == meet(GROUPS, 6)
    direct = set.intersection(*GROUPS)
    print('direct', sorted(direct), 'limit 6', meet(GROUPS, 6), 'limit 1', meet(GROUPS, 1))
    for inputs in ({3, 4, 5, 6}, {3, 4, 6}):
        print('inputs', sorted(inputs), 'reachable', reachable(direct, inputs, 6))


if __name__ == '__main__':
    demo()
