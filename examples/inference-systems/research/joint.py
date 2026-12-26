"""Choose a verification length per request, then try the real Pool operations."""

from fractions import Fraction as F
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from engine.pages import Pool
from speculation.budget import RATES, allocate, options, reward

HISTORY = {"B": 2, "A": 3}


def extra(length, rows, width):
    """All old versions stay live. Each new branch writes into private pages."""
    return (length % width + rows + width - 1) // width


def choose(rates, lengths, width, row_limit, free):
    """Multiple-choice knapsack. None means even the mandatory rows won't fit."""
    states = {(0, 0): (F(0), ())}
    for chain, length in zip(rates, lengths, strict=True):
        after = {}
        for r in range(1, len(chain) + 2):
            pages = extra(length, r, width)
            gain = reward((chain,), (r,))
            for (used, taken), (value, plan) in states.items():
                key = used + r, taken + pages
                if key[0] > row_limit or key[1] > free:
                    continue
                candidate = value + gain, plan + (r,)
                if key not in after or candidate > after[key]:
                    after[key] = candidate
        states = after
    return max(states.values())[1] if states else None


def reserve(pool, plan, copy):
    """Atomically acquire both branches before issuing work. Copy is synchronous."""
    staged = {}
    try:
        for parent, r in zip(HISTORY, plan, strict=True):
            branch = (parent, 1)
            pool.fork(parent, branch)
            try:
                draft = pool.reserve(branch, r, copy)
            except BaseException:
                pool.drop(branch)
                raise
            staged[branch] = draft
    except BaseException:
        rollback(pool, staged)
        raise
    return staged


def rollback(pool, staged):
    for branch, draft in staged.items():
        pool.finish(branch, draft, abort=True)
        pool.drop(branch)


def pressure(capacity, busy=False):
    pool = Pool(capacity, 2)
    mem = {}
    for name, length in HISTORY.items():
        pool.open(name)
        t = pool.reserve(name, length, None)
        for i in range(length):
            mem[t.locate(i, 2)] = (name, i)
        pool.finish(name, t)
    if busy:
        pool.open("old")
        t = pool.reserve("old", 1, None)
        pool.finish("old", t)
        ticket, _ = pool.pin("old")
        pool.drop("old")

    def copy(src, dst, n):
        for i in range(n):
            mem[dst, i] = mem[src, i]

    def snapshot():
        assert not pool.pending
        for name, length in HISTORY.items():
            t = pool.current(name)
            assert all(mem[t.locate(i, 2)] == (name, i) for i in range(length))
        return pool.tables.copy(), pool.refs[:], pool.readers[:], pool.free()

    before = snapshot()
    free = len(pool.free())
    best = choose(RATES, HISTORY.values(), 2, 5, free)
    print("capacity", capacity, "busy", busy, "free", free, "choice", best)
    feasible = []
    for plan in options(RATES):
        if sum(plan) > 5:
            continue
        cost = sum(extra(h, r, 2) for h, r in zip(HISTORY.values(), plan, strict=True))
        try:
            staged = reserve(pool, plan, copy)
        except MemoryError:
            assert cost > free
            state = "rollback"
        else:
            assert cost == free - len(pool.free())
            for (name, _), t in staged.items():
                for i in range(HISTORY[name], t.length):
                    mem[t.locate(i, 2)] = ("scratch", i)
                assert all(mem[t.locate(i, 2)] == (name, i) for i in range(HISTORY[name]))
            rollback(pool, staged)
            feasible.append((reward(RATES, plan), plan))
            state = "fits"
        assert snapshot() == before
        if sum(plan) == 5:
            print(plan, "gain", reward(RATES, plan), "pages", cost, state)
    assert best == (max(feasible)[1] if feasible else None)
    if busy:
        pool.complete(ticket)
        print("retired", choose(RATES, HISTORY.values(), 2, 5, len(pool.free())))
    for name in HISTORY:
        pool.drop(name)
    assert len(pool.free()) == capacity and not pool.leases
    return best


def selection_bias():
    """Can a length choice leak the first proposal with a fixed total budget?"""
    def schedule(c2):
        rates = ((F(7, 8), F(1, 8)), (F(3, 4), c2))
        assert allocate(rates, 4) == (2, 2)
        return choose(rates, (3, 3), 2, 4, 3)

    # Right request proposes A/B with equal probability. On verification
    # it emits A with probabilities 1 and 1/2. Without it, P(A)=3/4.
    def probability(cases):
        plans = [schedule(c) for c in cases]
        out = sum(
            F(1, 2) * (p if plan[1] >= 2 else F(3, 4))
            for plan, p in zip(plans, (F(1), F(1, 2)), strict=True)
        )
        print("plans given first A/B", plans, "P(output A)", out)
        return out

    late = probability((F(4, 5), F(1, 5)))
    early = probability((F(3, 5), F(3, 5)))
    assert late == F(7, 8) and early == F(3, 4)


if __name__ == "__main__":
    assert allocate(RATES, 5) == (3, 2)
    for capacity, expect in ((4, None), (5, (2, 1)), (6, (2, 3)), (7, (3, 2))):
        actual = pressure(capacity)
        assert actual == expect
    busy = pressure(7, True)
    assert busy == (2, 3)
    rates = ((F(7, 8), F(1, 8)), (F(3, 4), F(3, 4)))
    best = choose(rates, (3, 3), 2, 4, 3)
    assert best == (1, 3)
    print("feasible greedy", reward(rates, (3, 1)), "optimum", best, reward(rates, best))
    selection_bias()
