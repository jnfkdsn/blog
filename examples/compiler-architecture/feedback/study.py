"""Small observable counterexamples and a cost model, with no compiler dependency."""
from dataclasses import replace
from machine import head, restore, run, tick


def counterexamples():
    tags = "AAABA"
    events = []
    state = run(tags, head(), events, stop=3)
    print("before", state, events)
    for _ in range(3):
        state, op = tick(tags, state, events)
        print(op, state, events)
    assert state == restore(2, 4, 9)
    wrong_k = replace(state, step=replace(state.step, k=9))
    for what, stack, prefix in [
        ("correct", state, events),
        ("duplicate", head(3, 9), events),
        ("omission", state, events[:-1]),
        ("wrong k", wrong_k, events),
    ]:
        out = prefix.copy()
        result = run(tags, stack, out)
        print(what, result.main.s, out)


def costs(row):
    """One request with A as the specialization. Charge building separately."""
    h = row.find("B")
    fast = len(row) if h < 0 else h + 20 + 8 * (len(row) - h - 1)
    return 5 * len(row), 2 * row.count("A") + 10 * row.count("B"), fast


def batch(rows):
    generic, pgo, trace = 120, 600, 300
    for row in rows:
        g, p, t = costs(row)
        generic += g
        pgo += p
        trace += t
    return generic, pgo, trace


if __name__ == "__main__":
    counterexamples()
    print("model: generic, PGO-A, trace-A")
    for label, row in (("late", "A"*63+"B"), ("early", "B"+"A"*63), ("drift", "B"*63+"A")):
        print(label, "one run", costs(row), "100 including build", batch([row]*100))
